import type { AorticExtension } from '@/simulator/anatomy/aorticExtension';
import type { BeamFrame } from '@/simulator/probe/pose';
import type { HeartModel, HeartPose } from '@/simulator/anatomy/heartModel';
import type { ThoraxModel } from '@/simulator/anatomy/thoraxModel';
import type { HeartClassifier } from '@/simulator/anatomy/sceneClassifier';
import type { PsfKernels } from './acoustic/psf';
import type { ScatterField } from './acoustic/scatterers';
import type { ConsoleState } from './postprocess/consolePipeline';
import type { NeuralScannerStyle } from './postprocess/neuralRefiner';
import { TINT_DEFAULT, type TintMapId } from './postprocess/tintMap';

export type { NeuralScannerStyle, TintMapId };

export type ImagingModality = '2d' | 'm-mode' | 'cmm' | 'color' | 'pw' | 'cw' | 'tdi';
export type LineDensity = 'low' | 'medium' | 'high';

/** Console settings that alter pixels (spec 7.8). Every field has an observable effect. */
export interface AcquisitionSettings {
  depthCm: number;
  sectorDeg: number;
  gainDb: number;
  tgcDb: number[]; // 8 bands, near → far
  dynamicRangeDb: number;
  frequencyMHz: number;
  harmonics: boolean;
  /** Use the harmonic slice width for lattice scatterers, as for the side-plane weights. */
  harmonicScatterElevation?: boolean;
  focusCm: number;
  lineDensity: LineDensity;
  persistence: number; // 0..1
  edgeEnhance: number; // 0..1 (smoothing when negative is not allowed; 0 = none)
  /** Structure-oriented anisotropic speckle reduction (SRI / XRES-style), 0..1. */
  sri?: number;
  /** Multi-angle spatial compounding (SonoCT-style), 0..1: reduces specular dropout on grazing walls and softens narrow shadows. */
  spatialCompound?: number;
  /** Polar-domain EchoRealNet-GL sim-to-real micro-refiner strength (0 = off, 1 = full multi-scanner realism). */
  neuralRefiner?: number;
  /** FiLM scanner profile for EchoRealNet-GL v10 ('vivid' | 'epiq' | 'pocus'; default 'vivid'). */
  neuralStyle?: NeuralScannerStyle;
  grayMap: 'linear' | 's-curve' | 'high-contrast' | 'clinical' | 'vivid';
  /** Clinical chroma tint LUT applied during presentation ('gray' | 'cool-blue' | 'sepia' | 'amber'). */
  tintMap?: TintMapId;
  invertLR: boolean;
  zoom: number; // 1 = none
  /** Default depth compensation of the console (dB/cm/MHz, two-way path); the console's own value when absent. */
  depthCompensationDbPerCmMHz?: number;
  /**
   * Transmit power of the 2D, M-mode and colour pulses (dB re the full drive, −20…0; absent = 0). It scales their
   * transmitted pressure, so their MI, TI and I_SPTA.3 (acousticOutputModes.ts), and their echoes against a receiver
   * noise that does not change, with the drive the indices show:
   * - the grey 2D and M-mode echo amplitude by the relative drive, squared with harmonics (`bmodeEchoGain`);
   * - the colour Doppler echo power of the colour box and of the colour M-mode line by the drive squared
   *   (`colorSignalPowerGain`), as far as each sample's headroom over the calibrated full-power colour
   *   (`colorPowerHeadroom`, colorDoppler.ts): the nearer echo, and the echo behind blood, is stronger than the
   *   calibration shows, so the colour thins from the far end, as it does with attenuation; the acoustic-shadow test
   *   does not move.
   * Gain amplifies echo and noise alike: it brightens what is left but does not restore the signal-to-noise ratio power
   * takes away. The spectral Doppler line (PW, CW, TDI) has its own power, `SpectralSettings.powerDb`.
   */
  powerDb?: number;
}

export const DEFAULT_ACQUISITION: AcquisitionSettings = {
  depthCm: 16,
  sectorDeg: 80,
  gainDb: -3,
  tgcDb: [0, 0, 0, 0, 0, 0, 0, 0],
  // Clinical cardiac B-mode profile (calibrated vs. 1,200 real human CAMUS frames): 70 dB DR, clinical tonal curve,
  // THI 2.5 MHz, crisp SRI (0.25), moderate compounding (0.4), and -3 dB default gain keeping cavities clean.
  dynamicRangeDb: 70,
  frequencyMHz: 2.5,
  harmonics: true,
  focusCm: 9,
  lineDensity: 'medium',
  persistence: 0.35,
  edgeEnhance: 0.1,
  sri: 0.25,
  spatialCompound: 0.4,
  grayMap: 'clinical',
  tintMap: TINT_DEFAULT,
  invertLR: false,
  zoom: 1,
  powerDb: 0,
};

/** Raw (pre-console) polar frame: linear echo amplitude per (line, sample). */
export interface PolarFrameSpec {
  lines: number;
  samples: number;
  sectorRad: number;
  depthCm: number;
  /** Elevation samples per point (1 = infinitely thin slice, 3 = weighted mean over the slice thickness). */
  elevationSamples: number;
  /** Focus depth (cm): lateral and elevational resolution degrade away from it. */
  focusCm: number;
}

export interface PolarFrame {
  spec: PolarFrameSpec;
  /** Linear envelope, lines*samples, index = line*samples + sample. Not read back when the GPU forms the display (decision 54). */
  amplitude: Float32Array;
  /** Per-sample structure id (for view analysis, Doppler masks, measurements). */
  structure: Uint8Array;
  /** Per-sample two-way transmission reaching that sample (for shadow-aware Doppler). */
  transmission: Float32Array;
  /** Per-sample tissue class. */
  tissue: Uint8Array;
  /**
   * Per-sample LV segment code of the tissue there (`anatomy/lvSegments.ts`, decision 152): 1–16 AHA, 17–20 the apical
   * cap by quadrant, 0 when the sample is not LV compact myocardium. From the classifier, never from the view's name.
   */
  segment: Uint8Array;
}

export function allocPolarFrame(spec: PolarFrameSpec): PolarFrame {
  const n = spec.lines * spec.samples;
  return {
    spec,
    amplitude: new Float32Array(n),
    structure: new Uint8Array(n),
    transmission: new Float32Array(n),
    tissue: new Uint8Array(n),
    segment: new Uint8Array(n),
  };
}

export interface ScenePhysics {
  frequencyMHz: number;
  harmonics: boolean;
  /** Width of the lattice scatterer correlation across the plane relative to the fundamental beam. */
  scatterElevationScale?: number;
  clutterLevel: number; // 0..1 from case + window
  /** 0..1 how poor the window is: reverberation clutter in the chest wall (decision 261; it no longer adds attenuation). */
  windowAttenuation: number;
  seed: number;
  /** Case "beam-width" artifact 0..1: widens the lateral beam away from the focus (renderer PSF). */
  beamWidth?: number;
  /** Case "side-lobe" artifact 0..1: raises the side lobes of the lateral response (renderer PSF, decision 155). */
  sideLobe?: number;
  /**
   * Index of the frame being formed: the flowing blood's speckle is a new realization in every frame (decision 163).
   * 0 when omitted.
   */
  bloodFrame?: number;
  /** Lattice shift of the smoke's swirl (`secShiftCells` of the simulated time); 0 when omitted. */
  secShift?: number;
  /** Multi-angle spatial compounding strength (0..1): steers ±14°·c virtual beams for specular/anisotropy/shadow compounding. */
  spatialCompound?: number;
  /** Left atrial / LAA blood-stasis spontaneous echo contrast intensity (0..1), derived purely from chamber hemodynamics. */
  secLa?: number;
  /** Left ventricular mid-apical low-flow spontaneous echo contrast intensity (0..1), derived purely from LV EF & dilation. */
  secLv?: number;
}

export interface Scene {
  heart: HeartModel;
  heartPose: HeartPose;
  thorax: ThoraxModel;
  physics: ScenePhysics;
  /**
   * A heart in place of the analytic one (decision 346): the CPU tracer asks it instead of `classifyHeart`. The
   * experimental anatomy of the app (decision 352) and the offline engines set it.
   */
  heartClassifier?: HeartClassifier;
  /** The same heart for the GPU port (decision 353): its pass A samples the volume instead of the analytic heart. */
  heartVolumeGpu?: HeartVolumeGpu;
  /** An image formation in place of the tracer's own (decision 354): the CPU tracer's. */
  imageFormation?: ImageFormation;
  /** The same formation for the GPU port (decision 354): point scatterers in pass A, its kernels, one look. */
  scatterGpu?: ScatterFieldGpu;
}

/**
 * How the tracer forms the image from its per-sample echoes. The app's: the lattice phasor anchored in tissue (decision
 * 52), detected in COMPOUND_LOOKS looks whose envelopes are averaged (decision 145), with the closed-form PSF of
 * `acoustic/psf.ts`. Offline engines and the experimental image of the app may bring instead point scatterers anchored
 * in tissue (decision 351), with the number of looks and the kernels they bring.
 */
export interface ImageFormation {
  looks: number;
  /** Point scatterers anchored in tissue in place of the lattice phasor; the engine brings their code. */
  scatterers?: ScatterField;
  /** PSF kernels for a frame geometry at the console's frequency and harmonic setting; the closed-form ones when absent. */
  kernels?: (
    spec: PolarFrameSpec,
    frequencyMHz: number,
    harmonics: boolean,
    beamWidthBoost?: number,
    sideLobeDb?: number | null,
  ) => PsfKernels;
}

/**
 * Point scatterers anchored in tissue as the GPU port forms them (decision 354): pass A compiled with `glsl` (which
 * defines `scatterPhasor`) writes their phasor into both looks, so the averaged envelope is the one look's, and the
 * port's PSF table is the formation's kernels. Built with the formation's code, outside the WebGL2 chunk.
 */
export interface ScatterFieldGpu {
  readonly key: string;
  readonly glsl: string;
  /** The looks whose envelopes are averaged: the second look of the port is left out with one. */
  readonly looks: number;
  kernels(
    spec: PolarFrameSpec,
    frequencyMHz: number,
    harmonics: boolean,
    beamWidthBoost?: number,
    sideLobeDb?: number | null,
  ): PsfKernels;
  /** Set the frame's wavenumber, seed and the scatterers' constants on pass A, in use. */
  frame(
    gl: WebGL2RenderingContext,
    prog: WebGLProgram,
    physics: { frequencyMHz: number; harmonics: boolean; seed: number },
  ): void;
}
export type { HeartClassifier };

/**
 * A heart read from a label volume, as the GPU port samples it (decision 353). The port compiles a variant of pass A with
 * `glsl` (which defines `classifyVolumeHeart`), uploads the volume once per `key`, binds its textures from `firstUnit`
 * and sets each frame's motion from the scene's pose. Built with the volume's code, outside the WebGL2 chunk.
 */
export interface HeartVolumeGpu {
  /** Unique per-instance/asset key for this bound heart's GPU textures. */
  readonly key: string;
  /**
   * Shader program variant key shared across all volume hearts that use the same GLSL source
   * (Ronda 75): decouples program caching from asset identity so switching cases/phenotypes never
   * recompiles WebGL2 Pass A shaders. Defaults to `key` when absent.
   */
  readonly programKey?: string;
  aorticContinuation?(pose: HeartPose): AorticExtension;
  readonly glsl: string;
  upload(gl: WebGL2RenderingContext): void;
  bind(gl: WebGL2RenderingContext, prog: WebGLProgram, firstUnit: number): void;
  frame(gl: WebGL2RenderingContext, prog: WebGLProgram, pose: HeartPose): void;
  /** Explicitly releases all 3D/2D WebGL textures and uniform caches when swapped out or disposed. */
  dispose?(gl: WebGL2RenderingContext): void;
}

/**
 * RendererBackend contract (spec 0.7, 30): produces raw polar frames for a beam/scene. Implemented
 * by the AtlasRenderer (default), the ProceduralSliceRenderer (anchor source + experimental
 * backend) and, in the future, WebGPU / remote backends. Scoring, cases, Doppler and UI never
 * depend on which backend produced the frame.
 */
/** Optional per-frame hints from the simulator (a backend may ignore them). */
export interface RenderHints {
  /** True when the probe has rested for a few frames: a render cache may keep frames only then. */
  stationary: boolean;
  /** Time the render of this frame may take (ms): 0.6 of the simulated frame interval. */
  budgetMs?: number;
  /** Scene (heart pose) at an arbitrary phase, so a render cache can fill the phase slots of a cine. */
  sceneAtPhase?: (phase: number) => Scene;
}

/** Console input of a display formed by the renderer: the settings and the console state it advances. */
export interface DisplayConsole {
  settings: AcquisitionSettings;
  state: ConsoleState;
  /** When false, skip reading back the LV segment channel from pass B (default true for compatibility). */
  needSegments?: boolean;
  /** Case/lab mirror-image artifact boost 0..1 (default 0: physical baseline mirror only). */
  mirror?: number;
}

/**
 * What the presentation of a colour field needs of the colour Doppler settings (the full `ColorSettings` lives in
 * doppler/color/colorDoppler.ts and satisfies this structurally): the box in polar coordinates, the scale the map
 * saturates at, and whether variance is shown. Declared here so the renderer never imports the Doppler engine.
 */
export interface ColorPresentSettings {
  boxThetaMinRad: number;
  boxThetaMaxRad: number;
  boxRMinCm: number;
  boxRMaxCm: number;
  scaleMps: number;
  baselineShiftMps?: number;
  showVariance: boolean;
  invert: boolean;
  palette?: import('./postprocess/colorMap').ColorPaletteId;
  /** A frozen field whose live invert differs from the acquired one: the stored velocities are painted negated. */
  flipSign?: boolean;
}

export interface RendererBackend {
  readonly id: 'atlas' | 'procedural' | 'webgl2-procedural' | 'webgpu-procedural' | 'remote-cuda';
  render(
    scene: Scene,
    beam: BeamFrame,
    spec: PolarFrameSpec,
    phase: number,
    out: PolarFrame,
    hints?: RenderHints,
  ): void;
  /**
   * Optional: render and form the displayed polar image in one go (GPU console, decision 54). Fills `display`
   * and the structure, tissue and transmission maps of `out` (not the amplitude) and advances the console
   * state. Returns false when this frame cannot be formed that way; the caller then uses `render` and the CPU
   * console.
   */
  renderDisplay?(
    scene: Scene,
    beam: BeamFrame,
    spec: PolarFrameSpec,
    phase: number,
    out: PolarFrame,
    hints: RenderHints | undefined,
    console: DisplayConsole,
    display: Uint8ClampedArray,
  ): boolean;
  /** Optional diagnostics for the dev HUD. */
  stats(): Record<string, number | string>;
  dispose(): void;
}

/**
 * The tier the clinical comparison calibrates the image on (`clinicalImage.ts`, decisions 69–70 and 144–146): three
 * elevation samples and the densest line and sample grid. The app shows it by default whenever the GPU forms the
 * image (`resolveQualityTier`, decision 154).
 */
export const CALIBRATED_TIER = 'high' as const;

export function polarSpecFor(
  settings: AcquisitionSettings,
  tier: 'low' | 'medium' | 'high',
): PolarFrameSpec {
  const baseLines =
    settings.lineDensity === 'low' ? 64 : settings.lineDensity === 'high' ? 160 : 112;
  const tierMul = tier === 'low' ? 0.75 : tier === 'high' ? 1.35 : 1;
  // Write-Zoom (HD Zoom): boost acoustic line and axial sampling density when zoomed in so valve cusps and LVOT
  // borders are genuinely crisper. The extra lines are not free: the CPU tracer's cadence charges them (36.9 → 26.3 Hz
  // at 2× on the medium tier); on the GPU the cadence leaves them out (`formingCadenceSpec`, frameRate.ts).
  const zoomBoost = settings.zoom > 1.05 ? Math.min(1.4, Math.sqrt(settings.zoom)) : 1;
  const lines = Math.round(((baseLines * tierMul * settings.sectorDeg) / 75) * zoomBoost);
  const samples = Math.round(
    (tier === 'low' ? 160 : tier === 'high' ? 320 : 224) *
      Math.sqrt(settings.depthCm / 16) *
      zoomBoost,
  );
  // slice-thickness averaging triples the classification work, so it is reserved for the high tier (GPU / offline)
  return {
    lines: Math.max(32, Math.min(320, lines)),
    samples: Math.max(96, Math.min(512, samples)),
    sectorRad: (settings.sectorDeg * Math.PI) / 180,
    depthCm: settings.depthCm,
    elevationSamples: tier === 'high' ? 3 : 1,
    focusCm: settings.focusCm,
  };
}

/** Reference polar frame of `CALIBRATED_TIER` at `DEFAULT_ACQUISITION` (16 cm, 80°, medium density, zoom 1). */
export const CALIBRATED_SPEC: PolarFrameSpec = polarSpecFor(DEFAULT_ACQUISITION, CALIBRATED_TIER);
