import { probeAngleDifferences } from '@/simulator/probe/poseComparison';
import { ROCK_LIMIT_DEG, TILT_LIMIT_DEG, type ProbeControl } from '@/simulator/probe/pose';
import type { FrameAcquisition, SimOutput } from '@/simulator/core/protocol';
import { DEFAULT_ANATOMICAL_MMODE } from '@/simulator/core/anatomicalMmode';
import type { PatientState } from '@/simulator/anatomy/thoraxModel';
import { isNeuralScannerStyle } from '@/simulator/renderer/postprocess/neuralStyle';
import { DEFAULT_ACQUISITION, type AcquisitionSettings } from '@/simulator/renderer/types';
import { DEFAULT_COLOR } from '@/simulator/doppler/color/colorSettings';
import { DEFAULT_SPECTRAL } from '@/simulator/doppler/spectral/spectralSettings';
import { clampPowerDb } from '@/simulator/renderer/acoustic/acousticOutput';
import { listCases } from '@/cases';
import { modePolicy } from '../modePolicy';
import { parsePrefs, pickPrefs } from '../prefs';
import type { NavCutMode, NavigatorLayers, SimStore, UiPrefs } from './types';

const PREF_KEY = 'echotwin.prefs.v1';

/**
 * The oldest cine offset the learner can review: over a frozen strip only the frames it shows (`SimOutput.cineFirst`),
 * else the whole cine.
 */
export function reviewableCineFirst(hud: Pick<SimOutput, 'cineLength' | 'cineFirst'> | null | undefined): number {
  return Math.min(0, hud?.cineFirst ?? -((hud?.cineLength ?? 1) - 1));
}

/** Identity distinguishes repeated requests for the same view. The preset remains current
 * until the next request, a manual move, a reset or a fresh session. */
let presetToken: { readonly viewId: string } | null = null;

export function nextPresetToken(viewId: string) {
  presetToken = { viewId };
  return presetToken;
}

export function currentPresetToken() {
  return presetToken;
}

export function cancelPendingPresets(): void {
  presetToken = null;
}

/** The view free practice opens on (decision 343). */
export const START_VIEW_ID = 'plax';

/**
 * A deliberately imperfect starting pose near the parasternal window (never a canonical view): where guided practice and
 * the exam start, so the learner acquires the view (decision 235). Free practice moves on to START_VIEW_ID (decision 343).
 */
export const START_PROBE: ProbeControl = {
  u: 3.4,
  v: 0.4,
  rotationDeg: 25,
  tiltDeg: 6,
  rockDeg: -4,
  pressure: 0.55,
};

/** The patient a session starts with: left lateral decubitus, at end-expiration (a scanner's «new patient»). */
export const DEFAULT_PATIENT: Readonly<PatientState> = { position: 'left-lateral', respiration: 'expiration', headElevationDeg: 0 };

/** Whether a probe is still at START_PROBE, untouched. */
export function atStartProbe(p: ProbeControl): boolean {
  return samePose(p, START_PROBE);
}

/** Whether two probe controls are the same pose, value for value. */
export function samePose(a: ProbeControl, b: ProbeControl): boolean {
  if (a.u !== b.u || a.v !== b.v || a.pressure !== b.pressure) return false;
  const d = probeAngleDifferences(a, b);
  return d.twist < 1e-7 && d.fan < 1e-7 && d.rock < 1e-7;
}

/**
 * Whether a frame was acquired for this case in this session (`sessionEpoch`): only such a frame is scored. The frames
 * still in flight when a case loads or an exam starts carry the view of the session before (an A4C credited at 91 in an
 * exam just begun).
 */
export function frameOfSession(
  acq: FrameAcquisition | undefined,
  s: { caseId: string; sessionEpoch: number },
): boolean {
  return acq !== undefined && acq.caseId === s.caseId && acq.sessionEpoch === s.sessionEpoch;
}

export function loadPrefs(): Partial<UiPrefs> {
  try {
    const raw = localStorage.getItem(PREF_KEY);
    if (!raw) return {};
    // validated key by key (prefs.ts): a stale or edited entry cannot put arbitrary keys or types into `ui`. The view
    // guide is not persisted, so it always starts hidden (decision 188)
    return parsePrefs(JSON.parse(raw));
  } catch {
    return {};
  }
}

export function savePrefs(ui: UiPrefs): void {
  try {
    localStorage.setItem(PREF_KEY, JSON.stringify(pickPrefs(ui)));
  } catch {
    /* storage unavailable */
  }
}

/**
 * The LV segment layer (decision 152) is shown on the cut map and the 3D heart only where hints are allowed: in exam
 * mode it is off whatever the saved preference, since its toggle lives in a panel exam mode hides.
 */
export function segmentLayerOn(s: Pick<SimStore, 'mode' | 'ui'>): boolean {
  return s.ui.navSegments && modePolicy(s.mode).hintsEnabled;
}

/** The segment layer of the ultrasound image (decision 153), off in exam mode like the others. */
export function imageSegmentsOn(s: Pick<SimStore, 'mode' | 'ui'>): boolean {
  return s.ui.imageSegments && modePolicy(s.mode).hintsEnabled;
}

/**
 * The θ beam–flow badge at the Doppler gate is a teaching aid: it reads the model's true flow direction, which no
 * scanner knows, so it follows «Ayudas de vista» and is off in exam mode like the other aids.
 */
export function flowAngleBadgeOn(s: Pick<SimStore, 'mode' | 'ui'>): boolean {
  return s.ui.showHints && modePolicy(s.mode).hintsEnabled;
}

/**
 * The intercostal tag beside the 3D probe («3.º EIC») stands in for palpating the ribs, a teaching cue: it follows
 * «Ayudas de vista» like the θ badge and is off in exam mode.
 */
export function intercostalTagOn(s: Pick<SimStore, 'mode' | 'ui'>): boolean {
  return s.ui.showHints && modePolicy(s.mode).hintsEnabled;
}

/** On-image 2D anatomical structure labels: teaching overlay strictly disabled in exam mode. */
export function imageAnatomyLabelsOn(s: Pick<SimStore, 'mode' | 'ui'>): boolean {
  return s.ui.imageAnatomyLabels && modePolicy(s.mode).hintsEnabled;
}

/** On-device pixel-only clinical AI contour overlay (MobileEchoUNet): strictly disabled in exam mode. */
export function imageAiSegOn(s: Pick<SimStore, 'mode' | 'ui'>): boolean {
  return Boolean(s.ui.imageAiSeg) && modePolicy(s.mode).hintsEnabled;
}

/** On-device pixel-only 2D Auto-Strain GLS overlay (EchoFlowNet): strictly disabled in exam mode. */
export function imageStrainOn(s: Pick<SimStore, 'mode' | 'ui'>): boolean {
  return Boolean(s.ui.imageStrain) && modePolicy(s.mode).hintsEnabled;
}

/** Projector / classroom presentation mode: clean maximized scanner plus dimmed dark-room chrome. */
export function isClassModeOn(ui: Pick<UiPrefs, 'minimal' | 'roomMode'>): boolean {
  return ui.minimal && ui.roomMode;
}

/** Toggle 1-click classroom presentation mode cleanly on or off. */
export function nextClassModeUi(
  ui: Pick<UiPrefs, 'minimal' | 'roomMode'>,
): Pick<UiPrefs, 'minimal' | 'roomMode'> {
  const next = !isClassModeOn(ui);
  return { minimal: next, roomMode: next };
}

export function navigatorLayers(s: Pick<SimStore, 'mode' | 'ui'>): NavigatorLayers {
  if (!modePolicy(s.mode).navigatorAnatomy)
    return {
      skin: true,
      skeleton: true,
      heart: false,
      chambers: false,
      valves: false,
      vessels: false,
      cut: false,
      cutMode: 'off',
      split: false,
      windows: false,
      axes: false,
    };
  const cutMode: NavCutMode = s.ui.navCutMode ?? (s.ui.navCut ? 'half' : 'off');
  return {
    skin: s.ui.navSkin,
    skeleton: s.ui.showSkeleton,
    heart: s.ui.navHeart,
    chambers: s.ui.navChambers,
    valves: s.ui.navValves,
    vessels: s.ui.navVessels,
    cut: cutMode !== 'off',
    cutMode,
    split: s.ui.navSplit,
    windows: s.ui.navWindows,
    axes: s.ui.navAxes,
  };
}

/**
 * Whether pointing at the image names the structure on the cut map: only while the map is on screen and paints
 * structures (segment layer off; off in exam mode, where the map is hidden), and never while a drag, a measuring
 * tool or the teaching pointer has the pointer, so the map does not flicker during a measurement.
 */
export function imageStructureHoverOn(
  s: Pick<SimStore, 'mode' | 'ui' | 'activeTool' | 'teachingPointerOn'>,
  dragging: boolean,
): boolean {
  return (
    !dragging &&
    s.activeTool === 'none' &&
    !s.teachingPointerOn &&
    s.ui.showTorso &&
    !s.ui.minimal &&
    !s.ui.railMini &&
    navigatorLayers(s).split &&
    !segmentLayerOn(s)
  );
}

/** A case drawn at random for an exam. */
export function drawExamCase(): string {
  const ids = listCases().map((c) => c.id);
  return ids[Math.floor(Math.random() * ids.length)] ?? ids[0]!;
}

/** The sessions started so far: each one's number travels with its frames (`SimInput.sessionEpoch`). */
let sessionCounter = 0;

export function restorePresetFrequency(s: Pick<SimStore, 'settings' | 'presetFrequency'>) {
  return s.presetFrequency
    ? { settings: { ...s.settings, frequencyMHz: DEFAULT_ACQUISITION.frequencyMHz }, presetFrequency: null }
    : {};
}

/** What a session starts from, when a case is loaded and when an exam begins (decision 235). */
export function freshSession(s: Pick<SimStore, 'settings' | 'color' | 'spectral' | 'ui'>) {
  cancelPendingPresets();
  return {
    settings: {
      ...DEFAULT_ACQUISITION,
      tgcDb: [...DEFAULT_ACQUISITION.tgcDb],
      // Visual display preferences survive patient switches; acquisition/case parameters reset cleanly
      grayMap: s.settings.grayMap,
      tintMap: s.settings.tintMap,
    },
    presetFrequency: null,
    presetDepthCm: null,
    a5cFramedPreset: null,
    trCwPreset: null,
    pwAlignPreset: null,
    sessionEpoch: ++sessionCounter,
    measurements: [],
    wallMotionReadings: [],
    aiReport: null,
    captures: [],
    frozen: false,
    cineOffset: 0,
    cineSpeed: 1 as const,
    probe: { ...START_PROBE },
    // a new patient, in 2D: the one-click IVC left the last case subcostal-supine in inspiration (the next PLAX opened
    // black behind the lung) and a study ended in CW opened the next case in CW
    patient: { ...DEFAULT_PATIENT },
    respirationSource: 'default' as const,
    windowDifficulty: 'case' as const,
    sweepManual: false,
    modality: '2d' as const,
    // Keep machine-level Color preferences (palette, asked wallFilterMps, scaleMps) while clearing case/ROI state
    color: {
      ...DEFAULT_COLOR,
      scaleMps: s.color.scaleMps,
      wallFilterMps: s.color.wallFilterMps,
      palette: s.color.palette ?? DEFAULT_COLOR.palette,
    },
    colorBoxCustom: false,
    pisaTarget: null, pisaPrepared: false,
    // Keep audio & strip tint preferences while clearing per-case spectral setup (invert, HPRF, power, gate, sweep)
    spectral: {
      ...DEFAULT_SPECTRAL,
      audioOn: s.spectral.audioOn,
      volume: s.spectral.volume,
      stripTintMap: s.spectral.stripTintMap ?? DEFAULT_SPECTRAL.stripTintMap,
    },
    // and each Doppler mode opens at its default scale: the reset skips setModality's save, so the memory held an
    // older setup of the last case, neither its last nor the default
    spectralByMode: {},
    cursorThetaRad: 0.05,
    gateDepthCm: 9,
    cursorCustom: false,
    cursorByMode: {},
    anatomicalMmode: { ...DEFAULT_ANATOMICAL_MMODE },
    cinePlaying: false,
    viewProgress: {},
    examFinished: false,
    examResult: null,
    presetAnim: null,
    targetViewId: null,
    impressionSelection: [],
    impressionChecked: false,
    artifactLab: null,
    error: null,
    // a tool armed in the last session put down, as «Finalizar» puts it down: the LVOT VTI armed on one case stayed
    // armed on the next case and in the exam
    activeTool: 'none' as const,
    activeMeasurementId: null,
    teachingPointerOn: false,
    teachingArrows: [],
    reviewMarkers: [],
    reviewNote: '',
    reviewSelectedId: null,
    reviewLinkParentId: null,
    reviewSource: null,
    reviewUndo: [],
    ui: {
      ...s.ui,
      reviewMode: false,
      ...(s.ui.consoleTab === 'revisar' ? { consoleTab: 'adquirir' as const } : {}),
    },
  };
}

/**
 * The probe within the app's limits. A tilt or rock equal to the probe `held` is left as it is: a dial read again from
 * the probe (`stepProbe`) may stand past its limit, and clamping it on a slide would turn the image.
 */
export function clampProbe(p: ProbeControl, held?: ProbeControl): ProbeControl {
  const dial = (k: 'tiltDeg' | 'rockDeg', lim: number) =>
    held && p[k] === held[k] ? p[k] : Math.max(-lim, Math.min(lim, p[k]));
  return {
    ...(p.grip ? { grip: p.grip } : {}),
    u: Math.max(-14, Math.min(14, p.u)),
    v: Math.max(-12, Math.min(11, p.v)),
    rotationDeg: ((((p.rotationDeg + 180) % 360) + 360) % 360) - 180,
    tiltDeg: dial('tiltDeg', TILT_LIMIT_DEG),
    rockDeg: dial('rockDeg', ROCK_LIMIT_DEG),
    pressure: Math.max(0, Math.min(1, p.pressure)),
  };
}

export function clampSettings(s: AcquisitionSettings): AcquisitionSettings {
  const depthCm = Math.max(6, Math.min(30, s.depthCm));
  return {
    ...s,
    depthCm,
    sectorDeg: Math.max(30, Math.min(100, s.sectorDeg)),
    gainDb: Math.max(-30, Math.min(30, s.gainDb)),
    dynamicRangeDb: Math.max(30, Math.min(90, s.dynamicRangeDb)),
    frequencyMHz: Math.max(1.5, Math.min(5, s.frequencyMHz)),
    focusCm: Math.max(2, Math.min(depthCm, s.focusCm)),
    persistence: Math.max(0, Math.min(0.9, s.persistence)),
    sri: s.sri === undefined ? undefined : Math.max(0, Math.min(1, s.sri)),
    spatialCompound:
      s.spatialCompound === undefined ? undefined : Math.max(0, Math.min(1, s.spatialCompound)),
    neuralRefiner:
      s.neuralRefiner === undefined
        ? undefined
        : Number.isFinite(s.neuralRefiner)
          ? Math.max(0, Math.min(1, s.neuralRefiner))
          : 0,
    neuralStyle:
      s.neuralStyle === undefined
        ? undefined
        : isNeuralScannerStyle(s.neuralStyle)
          ? s.neuralStyle
          : 'vivid',
    zoom: Math.max(1, Math.min(2.5, s.zoom)),
    powerDb: clampPowerDb(s.powerDb),
  };
}
