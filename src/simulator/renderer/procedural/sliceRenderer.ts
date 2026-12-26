import { SHEET_MARGIN_CM } from '@/simulator/anatomy/mitralValve';
import type { BeamFrame } from '@/simulator/probe/pose';
import type { ImageFormation, PolarFrame, PolarFrameSpec, RendererBackend, Scene } from '../types';
import type { Phasor } from '../acoustic/scatterers';
import {
  bloodDrift,
  sceneSpeckleClock,
  SPECKLE_CARRIER_GAIN,
  SPECKLE_RESIDUAL_GAIN,
  speckleResidual,
} from '../acoustic/speckleTime';
import { myoLaminarNoise, wavenumberRadPerCm } from '../acoustic/scatterers';
import { sceneClassifier } from '@/simulator/anatomy/sceneClassifier';
import { torsoToHeart } from '@/simulator/anatomy/heartFrame';
import { smoothstep } from '@/core/vec3';
import { leftPosteriorPleuralRecess } from '@/simulator/anatomy/thoraxModel';
import { lungBoundaryEchoWeight } from '../acoustic/pleuralBoundary';
import {
  makeSample,
  TISSUE_PROPS,
  Tissue,
  Structure,
  type TissueSample,
} from '@/simulator/anatomy/tissue';
import { latticeNoise3, sceneLattice } from '@/core/noise';
import {
  buildLineKernels,
  buildPsfKernels,
  effectiveBeamWidthBoost,
  effectiveSideLobeDb,
  formEnvelope,
  lineKernelKey,
  psfKey,
  sectorLineCos,
  sliceHalfWidthCm,
  type LineKernels,
  type PsfKernels,
} from '../acoustic/psf';
import {
  ATTEN_NP_PER_DB,
  attenuationFrequencyMHz,
  BLOOD_DECORRELATION_CELLS,
  CHEST_WALL_ATTEN_DB,
  SOFT_TISSUE_ATTEN_DB,
  softTissueTransmission,
  BLOOD_HARMONIC_SIGMA,
  SEC_BASE_FLOOR,
  SEC_DRIFT_X,
  SEC_DRIFT_Y,
  SEC_FREQ,
  SEC_GAIN,
  SEC_LAA_BOOST,
  secNow,
  secOrificeKeep,
  elementPhaseK,
  steeringGain,
  CALCIUM_AMP,
  mineralAttenNp,
  CALCIUM_ATTEN_THRESHOLD,
  CALCIUM_BASE,
  CALCIUM_FREQ,
  CALCIUM_GAIN,
  CALCIUM_OFFSET,
  calciumNodule,
  CALC_TAIL_GAIN,
  CLUTTER_FREQ,
  LV_WALL_CLUTTER_DECAY_CM,
  chestWallDiffuseHaze,
  chestWallPathSurvival,
  chestWallSource,
  lvWallClutterMix,
  CLUTTER_IM_A,
  CLUTTER_IM_B,
  CLUTTER_LINE_FREQ,
  CLUTTER_RE_A_X,
  CLUTTER_RE_B,
  HETERO_FREQ,
  HETERO_DB_CARDIAC_FIBROUS,
  lvMyoHeteroDb,
  lvMyoFineDb,
  lvMyoMacroDb,
  lvEndoTrabecularDb,
  lvMyoGrainScale,
  FASCIA_DEPTH_SCALE,
  FASCIA_LAT_SCALE,
  FAT_FASCIA_DB,
  FAT_FASCIA_FREQ,
  FAT_FASCIA_OFFSET,
  MUSCLE_FASCIA_DB,
  LIVER_FINE_DB,
  LIVER_FINE_FREQ,
  LIVER_FINE_OFFSET,
  MYO_FINE_FREQ,
  MYO_FINE_OFFSET,
  MYO_MACRO_FREQ,
  MYO_MACRO_OFFSET,
  MYO_TRABEC_FREQ,
  MYO_TRABEC_OFFSET,
  lungClutterDecay,
  MITRAL_ANNULUS_BLOOD_SPECULAR,
  mitralAnnulusBackscatter,
  mitralInsertionShare,
  softMitralAnnulusShare,
  FIBROUS_CENTRE_DB,
  RIGHT_WALL_DIFFUSE,
  RIGHT_WALL_OBLIQUE,
  atrialDiffuseGain,
  wallRoughnessCm,
  LEAFLET_DIFFUSE_FLOOR,
  PERI_DIFFUSE_FLOOR,
  PERI_LAMINAR_GAIN,
  DIAPHRAGM_LAMINAR_GAIN,
  laminarDiffuseGain,
  pericardiumRegionalGain,
  GREAT_VESSEL_DIFFUSE_SCALE,
  GREAT_VESSEL_GRAZING_FLOOR,
  GREAT_VESSEL_SPECULAR_SCALE,
  ARCH_BRANCH_DIFFUSE_SCALE,
  ARCH_BRANCH_SPECULAR_SCALE,
  SUP_MEDIAST_FASCIA_SCALE,
  DIAPHRAGM_DIFFUSE_SCALE,
  DIAPHRAGM_SPECULAR,
  CHORD_DIFFUSE_FLOOR,
  AV_CLOSED_GRAZING_FLOOR,
  AV_GRAZING_DIFFUSE_BOOST,
  MV_GRAZING_DIFFUSE_BOOST,
  MV_CLOSED_GRAZING_FLOOR,
  MV_POST_OPEN_ATTEN,
  TV_GRAZING_DIFFUSE_BOOST,
  PV_GRAZING_DIFFUSE_BOOST,
  HETERO_OFFSET,
  heteroDb,
  MYO_ANISO_FLOOR,
  MYO_ANISO_RADIAL_EPS,
  MYO_SHEET_NORM_SCALE,
  MYO_SHEET_TANG_SCALE,
  lvApicalSheetGain,
  lvBloodEnhanceGain,
  effusionEnhanceCap,
  periBloodEnhanceGain,
  pleuralBloodEnhanceGain,
  myoCvibAniso,
  myoCvibGain,
  lvWallDisarrayIb,
  myoDisarrayGain,
  myoHelixGain,
  myoFibreGain,
  myoSheetGain,
  myoPatch,
  myoBundleGain,
  myoScarGain,
  MYO_DISORDER_FREQ,
  MYO_CARRIER_HALF_CM,
  lvCircumferentialDropout,
  rvSeptalDiffuseGain,
  RV_CROSS_FIBRE_POWER,
  papillaryFibreGain,
  PHASOR_IM_A,
  PHASOR_IM_B,
  PHASOR_NORM,
  PHASOR_RE_B,
  PLEURA_SLOPE_WINDOW_CM,
  pleuralCoherence,
  pleuralIncidenceCos,
  transducerRingdown,
  ringdownMod,
  RINGDOWN_CM,
  focusingGain,
  harmonicEchoGain,
  membraneWeight,
  membraneSigma,
  membraneOccupancy,
  membraneFaceGain,
  cordAngularGain,
  cordOccupancy,
  HARMONIC_ELEVATION_WIDTH_SCALE,
  CUSP_REFERENCE_CM,
  coaptationWeight,
  cordAlignment,
  cordWeight,
  COMPOUND_LOOKS,
  COMPOUND_STEER_RAD,
  LOOK_SHIFT,
  GRAIN_GAIN,
  GRAIN_OFFSET,
  SCATTER_FREQ,
  SCATTER_FREQ_RATIO,
  SPECULAR_GAIN,
  SPEC_TAIL_DECAY_CM,
  SPEC_TAIL_GAIN,
  SPEC_TAIL_THRESHOLD,
  wallInterfaceEcho,
  interfaceTailSource,
  contactCoupling,
  TRANSMISSION_FLOOR,
  ELEVATION_SIGMA_PER_HALF_WIDTH,
  elevSideWeightAt,
  beamHalfWidthCm,
  STRONG_SCATTERER_FRACTION,
  VALVE_SNAP_DIFFUSE_BOOST,
  VALVE_SNAP_SPEC_DROP,
  valveSnapTrail,
} from '../acoustic/acoustics';
import {
  beamMarch,
  beamWindowHalfLines,
  chestWallClutter,
  chestWallReverbAt,
  clutterLoss,
  grainCoef,
  torsoToHeartDir,
  windowClutterAt,
  type LineContext,
} from './beamMarch';
import { applyLungMarginPenumbra, drawLungFrame, lungEcho, pleuraEcho } from './lungEcho';
import { MmodeLineBuffers, synthesizeMmodeLine } from './mmodeScatter';

export { beamMarch, clutterLoss };

// lattice offsets as scalars: the inner loops read them per sample
const [PRB_X, PRB_Y, PRB_Z] = PHASOR_RE_B;
const [PIA_X, PIA_Y, PIA_Z] = PHASOR_IM_A;
const [PIB_X, PIB_Y, PIB_Z] = PHASOR_IM_B;
const [HET_X, HET_Y, HET_Z] = HETERO_OFFSET;
const [LIVER_FX, LIVER_FY, LIVER_FZ] = LIVER_FINE_OFFSET;
const [FAT_FX, FAT_FY, FAT_FZ] = FAT_FASCIA_OFFSET;
const [MYO_FX, MYO_FY, MYO_FZ] = MYO_FINE_OFFSET;
const [MYO_MX, MYO_MY, MYO_MZ] = MYO_MACRO_OFFSET;
const [MYO_TX, MYO_TY, MYO_TZ] = MYO_TRABEC_OFFSET;
const [GR_X, GR_Y, GR_Z] = GRAIN_OFFSET;
const [CAL_X, CAL_Y, CAL_Z] = CALCIUM_OFFSET;
const [CRB_X, CRB_Y] = CLUTTER_RE_B;
const [CIA_X, CIA_Y, CIA_Z] = CLUTTER_IM_A;
const [CIB_X, CIB_Y, CIB_Z] = CLUTTER_IM_B;
const MMODE_ANN_LAT_OFFSETS = [-0.12, 0.12, -0.22, 0.22, -0.34, 0.34] as const;
const MMODE_AML_LAT_OFFSETS = [-0.14, 0.14, -0.22, 0.22] as const;

/** One steered look. The circumferential grazing correction uses the current
 * azimuth while diffuse power sees the transported fibre, including torsion. */
function wallLook(q: TissueSample, dx: number, dy: number, dz: number, lv: boolean, ib: number, scarDb: number): number {
  const frame = q.myo && q.myo.u >= 0 ? q.myo : undefined;
  const x = frame ? frame.n[0] : q.mx, y = frame ? frame.n[1] : q.my;
  const rr = Math.sqrt(x * x + y * y);
  const dphi = rr > MYO_ANISO_RADIAL_EPS ? (dy * x - dx * y) / rr : 0;
  const g = frame
    ? myoFibreGain(dx * frame.f[0] + dy * frame.f[1] + dz * frame.f[2])
    : myoHelixGain(dphi, dz, q.transmural >= 0 ? q.transmural : 0.5);
  const gain = lv ? lvCircumferentialDropout(g, dphi) : g;
  if (!frame) return gain;
  const normalCos = dx * frame.n[0] + dy * frame.n[1] + dz * frame.n[2];
  return myoSheetGain(gain, normalCos, lv ? ib : 1, scarDb > 0 && q.segment > 0 ? q.scar : 0, lv ? frame.u : -1);
}

/** Variance of the scattering population in reference space. Only old
 * classifications without a myocardial frame use the two-scale fallback. */
function wallPatch(q: TissueSample, wallIb: number, scarDb: number, latB: Uint8Array, latC: Uint8Array): number {
  const w = q.myo!;
  const laminar = myoLaminarNoise(w.m, w.f0, w.s0, latC);
  const granular = latticeNoise3(
    w.m[0] * MYO_DISORDER_FREQ, w.m[1] * MYO_DISORDER_FREQ, w.m[2] * MYO_DISORDER_FREQ, latB,
  );
  return myoPatch(laminar, granular, w.u, wallIb, scarDb > 0 && q.segment > 0 ? q.scar : 0);
}

/** True for intracardiac structures (matching `kind === 2` / `heartFlag > 0` in 2D `renderLine`). */
function isCardiacStructure(s: number): boolean {
  return (
    s !== Structure.None &&
    (s < Structure.ChestWall || s > Structure.Spine) &&
    s !== Structure.DescendingAorta &&
    s !== Structure.Diaphragm &&
    s !== Structure.Stomach &&
    s < Structure.Esophagus
  );
}

/** Normalized opening/closing snap speed (0..1) of the valve owning `structure`. */
function valveSnapFor(
  structure: Structure,
  state: Scene['heartPose']['state'],
): number {
  if (structure === Structure.MitralAnterior || structure === Structure.MitralPosterior)
    return state.mvSnap ?? 0;
  if (structure === Structure.AorticValve) return state.avSnap ?? 0;
  if (structure === Structure.TricuspidValve) return state.tvSnap ?? 0;
  if (structure === Structure.PulmonaryValve) return state.pvSnap ?? 0;
  return 0;
}

/**
 * The speckle lattices A, B and C a scene's seed gives the slice renderer: the scene's lattices 0-2 (core/noise.ts
 * sceneLattice), which the GPU uploads as channels 0-2 of its noise texture (glHelpers.ts noiseLatticeTexels).
 */
export function speckleLattices(seed: number): Pick<LineContext, 'latA' | 'latB' | 'latC'> {
  return { latA: sceneLattice(seed, 0), latB: sceneLattice(seed, 1), latC: sceneLattice(seed, 2) };
}

/**
 * Procedural slice renderer: marches every scanline through the parametric thorax + heart model and forms
 * the image the way a scanner does (decision 52). Per sample it computes the incoherent tissue backscatter σ
 * (tissue reflectivity × myocardial anisotropy × heterogeneity), the coherent specular echo of an interface
 * crossing the sample (∝ |n·d|⁴) and a complex scatterer phasor anchored in tissue coordinates; the complex
 * signal σ·z + specular is multiplied by the two-way frequency-dependent transmission (shadowing), pleural
 * reverberation and near-field clutter are added, and the separable PSF + envelope detection of
 * `acoustic/psf.ts` produces the linear amplitude. No wave propagation, no RF carrier.
 *
 * Output amplitude is linear and *pre-console*: gain/TGC/compression/persistence are applied later
 * so every console control remains causal on this same frame.
 */
export type { ImageFormation };
export const LATTICE_FORMATION: ImageFormation = { looks: COMPOUND_LOOKS };

export class ProceduralSliceRenderer implements RendererBackend {
  readonly id = 'procedural' as const;
  /** The formation of the frame being formed: the scene's when it brings one (decision 354), else the tracer's own. */
  private active: ImageFormation;

  constructor(private readonly formation: ImageFormation = LATTICE_FORMATION) {
    this.active = formation;
  }
  private phasor: Phasor = { re: 0, im: 0 };
  private sample = makeSample();
  private sample2 = makeSample();
  private lastMs = 0;
  private lastSamples = 0;
  private re = new Float32Array(0);
  private im = new Float32Array(0);
  private tmpRe = new Float32Array(0);
  private tmpIm = new Float32Array(0);
  private tmpAmp = new Float32Array(0);
  /** Attenuation increment of each sample (Np), for the beam-averaged march of a frame (decision 144). */
  private atten = new Float32Array(0);
  private prefix = new Float32Array(0);
  /** The chest wall's reverberation of each sample and look before its loss, and whether the sample is heart (decision 312). */
  private clutRe = new Float32Array(0);
  private clutIm = new Float32Array(0);
  private heartFlag = new Uint8Array(0);
  /** cos θ of each frame line (float, as packed for the GPU): the steered aperture's foreshortening. */
  private lineCos: Float32Array = new Float32Array(0);
  private lungShare = new Float32Array(0);
  private lungCoh = new Float32Array(0);
  /** Sample of each frame line where it enters lung, −1 where it does not (decision 221). */
  private lungEntry = new Int32Array(0);
  private lungEntryEcho = new Float32Array(0);
  private lungPlGain = new Float32Array(0);
  private lungRevGain = new Float32Array(0);
  private lineDhz = new Float32Array(0);
  private mmode = new MmodeLineBuffers();
  private ammLatCells = new Float32Array(0);
  private ammElevCells = new Float32Array(0);
  private psf: PsfKernels | null = null;
  private linePsf: LineKernels | null = null;
  private acA = { sigma: 0, spec: 0, bundle: 1 };
  private acB = { sigma: 0, spec: 0, bundle: 1 };

  stats(): Record<string, number | string> {
    return { renderMs: Number(this.lastMs.toFixed(2)), samplesPerFrame: this.lastSamples };
  }
  dispose(): void {}

  /** PSF kernels for this frame geometry and probe settings (also uploaded by the GPU port). */
  kernels(scene: Scene, spec: PolarFrameSpec): PsfKernels {
    const f = scene.imageFormation ?? this.formation;
    const { frequencyMHz, harmonics, windowAttenuation } = scene.physics;
    const bw = effectiveBeamWidthBoost(scene.physics.beamWidth, windowAttenuation, harmonics);
    const lobes = effectiveSideLobeDb(scene.physics.sideLobe, windowAttenuation, harmonics);
    if (f.kernels) return f.kernels(spec, frequencyMHz, harmonics, bw, lobes);
    if (!this.psf || this.psf.key !== psfKey(spec, frequencyMHz, harmonics, bw, lobes))
      this.psf = buildPsfKernels(spec, frequencyMHz, harmonics, bw, lobes);
    return this.psf;
  }

  render(
    scene: Scene,
    beam: BeamFrame,
    spec: PolarFrameSpec,
    _phase: number,
    out: PolarFrame,
  ): void {
    const t0 = performance.now();
    out.timeS = scene.physics.timeS;
    const n = spec.lines * spec.samples;
    this.active = scene.imageFormation ?? this.formation;
    const looks = this.active.looks;
    if (this.re.length !== n * looks) {
      // one complex signal per compounding look (decision 145)
      this.re = new Float32Array(n * looks);
      this.im = new Float32Array(n * looks);
      this.tmpRe = new Float32Array(n);
      this.tmpIm = new Float32Array(n);
      this.tmpAmp = new Float32Array(n);
      this.atten = new Float32Array(n);
      this.prefix = new Float32Array((spec.lines + 1) * spec.samples);
      this.clutRe = new Float32Array(n * looks);
      this.clutIm = new Float32Array(n * looks);
      this.heartFlag = new Uint8Array(n);
      this.lungShare = new Float32Array(n);
    }
    this.clutRe.fill(0);
    this.clutIm.fill(0);
    this.tmpAmp.fill(0); // no source outside the body or beyond the first lung hit
    this.heartFlag.fill(0);
    // Reuse the PSF scratch space until the complex echoes have been scaled.
    const mineral = this.tmpRe;
    const doppler = out.dopplerTransmission ??= new Float32Array(n);
    const kernels = this.kernels(scene, spec);
    const ctx = this.prepare(scene, beam, spec);
    if (this.lungEntry.length !== spec.lines) {
      this.lungEntry = new Int32Array(spec.lines);
      this.lungEntryEcho = new Float32Array(spec.lines);
      this.lungPlGain = new Float32Array(spec.lines);
      this.lungRevGain = new Float32Array(spec.lines);
      this.lungCoh = new Float32Array(spec.lines);
      this.lineDhz = new Float32Array(spec.lines);
    }
    this.lungEntry.fill(-1);
    const ez = scene.heart.frame.ez;
    for (let li = 0; li < spec.lines; li++) {
      const theta = -spec.sectorRad / 2 + (spec.sectorRad * (li + 0.5)) / spec.lines;
      const ct = Math.cos(theta),
        sn = Math.sin(theta);
      this.lineDhz[li] =
        (beam.forward.x * ct + beam.lateral.x * sn) * ez.x +
        (beam.forward.y * ct + beam.lateral.y * sn) * ez.y +
        (beam.forward.z * ct + beam.lateral.z * sn) * ez.z;
      this.renderLine(
        ctx,
        theta,
        li,
        li * spec.samples,
        this.re,
        this.im,
        out.structure,
        out.transmission,
        out.tissue,
        this.atten,
        out.segment,
        this.clutRe,
        this.clutIm,
        this.heartFlag,
        kernels,
        mineral,
      );
    }
    drawLungFrame(
      ctx,
      spec,
      this.lungEntry,
      this.lungEntryEcho,
      this.active.looks,
      this.re,
      this.im,
      out.transmission,
      this.clutRe,
      this.clutIm,
      this.lungCoh,
    );
    // the march of the beam, not of the pencil line (decision 144): the echoes scaled by its transmission
    beamMarch(
      this.re,
      this.im,
      out.transmission,
      out.tissue,
      this.atten,
      spec,
      ctx.contact,
      this.prefix,
      looks,
      {
        re: this.clutRe,
        im: this.clutIm,
        heart: this.heartFlag,
        fAtten: ctx.fAtten,
        steerKTx: ctx.steerKTx,
        steerKRx: ctx.steerKRx,
      },
      ctx.spatialCompound,
      this.lungShare,
      { st: out.structure, lineDhz: this.lineDhz },
      this.lungPlGain,
      this.lungRevGain,
      { fraction: mineral, doppler, frequencyMHz: scene.physics.frequencyMHz, fAtten: ctx.fAtten },
      ctx.harm ? { frequencyMHz: scene.physics.frequencyMHz, direct: this.tmpIm } : undefined,
    );
    applyLungMarginPenumbra(
      ctx,
      spec,
      this.lungEntry,
      this.lungEntryEcho,
      this.lungCoh,
      this.lungShare,
      out.tissue,
      out.transmission,
      looks,
      this.re,
      this.im,
      this.lungPlGain,
      this.lungRevGain,
    );
    // the looks are detected one by one and their envelopes averaged (compounding, decision 145)
    out.amplitude.fill(0);
    // each line's cos θ as the GPU reads it packed in float: the steered aperture's foreshortening (psf.ts formEnvelope)
    this.lineCos = sectorLineCos(spec.lines, spec.sectorRad, this.lineCos);
    for (let k = 0; k < looks; k++) {
      formEnvelope(
        this.re.subarray(k * n, (k + 1) * n),
        this.im.subarray(k * n, (k + 1) * n),
        spec.lines,
        spec.samples,
        kernels,
        this.tmpAmp,
        this.tmpRe,
        this.tmpIm,
        this.lineCos,
      );
      const amp = out.amplitude,
        ta = this.tmpAmp,
        w = 1 / looks;
      for (let i = 0; i < n; i++) amp[i]! += ta[i]! * w;
    }
    this.lastMs = performance.now() - t0;
    this.lastSamples = n;
  }

  /** Kernels and level scales of an M-mode line of `samples` samples drawn under the frame geometry `frame` (decision 84). */
  lineKernels(scene: Scene, frame: PolarFrameSpec, samples: number): LineKernels {
    const { frequencyMHz, harmonics, windowAttenuation } = scene.physics;
    const bw = effectiveBeamWidthBoost(scene.physics.beamWidth, windowAttenuation, harmonics);
    if (
      !this.linePsf ||
      this.linePsf.key !== lineKernelKey(frame, samples, frequencyMHz, harmonics, bw)
    )
      this.linePsf = buildLineKernels(frame, samples, frequencyMHz, harmonics, bw);
    return this.linePsf;
  }

  /**
   * One M-mode line at angle theta (rad) through `samples` samples over the frame depth (decision 84). The line is finer
   * than a frame line so an echo moves continuously between columns, keeps the frame's levels (`LineKernels`), and draws
   * its scatterer phasor on a lattice aligned with the beam whose cell across the beam is the beam width: a line has no
   * lateral neighbours to average, and tissue sliding through it decorrelates over the beam and not over a 0.4 mm cell.
   * Blood is the exception: its scatterers flow a scatterer cell in a pulse interval or two (0.4 mm at 20 cm/s in 2 ms), so
   * its phasor is drawn anew for every `pulse` instead of streaking the cavity like still tissue. The slice-thickness side
   * planes are not sampled.
   */
  renderMmodeLine(
    scene: Scene,
    beam: BeamFrame,
    frame: PolarFrameSpec,
    samples: number,
    theta: number,
    pulse: number,
    amp: Float32Array,
    st: Uint8Array,
    tr: Float32Array,
    ti: Uint8Array,
  ): void {
    const spec: PolarFrameSpec = { ...frame, samples, elevationSamples: 1 };
    const k = this.lineKernels(scene, frame, samples);
    const ctx = this.prepare(scene, beam, spec);
    ctx.line = this.mmode.prepare(samples, k, beam, scene.heart.frame, theta, pulse);
    const li = Math.max(
      0,
      Math.min(
        frame.lines - 1,
        Math.floor(((theta + frame.sectorRad / 2) / frame.sectorRad) * frame.lines),
      ),
    );
    this.renderLine(ctx, theta, li, 0, this.mmode.re, this.mmode.im, st, tr, ti);
    synthesizeMmodeLine(this.mmode, ctx, k, frame.depthCm, samples, st, ti, amp);
  }

  /**
   * Adjustable Anatomical M-Mode (AMM) line between arbitrary sector-plane endpoints `p0 -> p1` (cm).
   * Classifies every uniform sample along the 3D segment (`analytic` or `rodero`), computes true
   * transducer beam geometry `(rBeam, thetaBeam, dBeam)` for real incidence, focusing and steering,
   * and reads two-way transmission/shadowing bilinearly from the latest 2D polar frame at O(1) cost.
   */
  renderAnatomicalMmodeLine(
    scene: Scene,
    beam: BeamFrame,
    frameSpec: PolarFrameSpec,
    samples: number,
    p0: { xCm: number; yCm: number },
    p1: { xCm: number; yCm: number },
    pulse: number,
    polarFrame: PolarFrame | null,
    amp: Float32Array,
    st: Uint8Array,
    tr: Float32Array,
    ti: Uint8Array,
  ): void {
    const spanCm = Math.max(0.5, Math.hypot(p1.xCm - p0.xCm, p1.yCm - p0.yCm));
    const ds = spanCm / samples;
    const segUx = (p1.xCm - p0.xCm) / spanCm;
    const segUy = (p1.yCm - p0.yCm) / spanCm;
    const segTheta = Math.atan2(segUx, segUy);

    const frameLineSamples = Math.max(64, Math.ceil(frameSpec.depthCm / 0.02));
    const kFrame = this.lineKernels(scene, frameSpec, frameLineSamples);
    const drFrameLine = frameSpec.depthCm / kFrame.samples;
    if (this.ammLatCells.length !== samples) {
      this.ammLatCells = new Float32Array(samples);
      this.ammElevCells = new Float32Array(samples);
    }
    const ammK: LineKernels = {
      ...kFrame,
      samples,
      lateralCells: this.ammLatCells,
      elevationCells: this.ammElevCells,
    };

    const spec: PolarFrameSpec = { ...frameSpec, depthCm: spanCm, samples, elevationSamples: 1 };
    const ctx = this.prepare(scene, beam, spec);
    const line = this.mmode.prepare(samples, ammK, beam, scene.heart.frame, segTheta, pulse);
    ctx.line = line;

    const { heart, physics } = scene;
    const { fAtten, harm, clutter, contact, fwdH, latH, nrmH, latA, latB, latC } = ctx;
    const rxK = wavenumberRadPerCm(physics.frequencyMHz, harm);
    const incAxial = kFrame.incoherentAxial;
    const mPulse = line.bloodCells / BLOOD_DECORRELATION_CELLS;
    const drSpecValve = Math.max(ds, Math.min(kFrame.frameDr, 0.055));
    const specValveScale =
      drSpecValve > ds
        ? kFrame.specular * Math.min(1, (ds / drSpecValve) * 1.45)
        : kFrame.specular;
    const dTheta = frameSpec.sectorRad / frameSpec.lines;
    const focus = frameSpec.focusCm;
    const myoIb = Math.pow(10, heart.anatomy.lv.myocardialBackscatterDb / 20);
    const scarDb = heart.anatomy.lv.scarBackscatterDb;
    const softMitral = softMitralAnnulusShare(heart.anatomy.mitral.calcification);
    const lineDrop = contactCoupling(contact);
    const ox = beam.origin.x,
      oy = beam.origin.y,
      oz = beam.origin.z;
    const nX = beam.normal.x,
      nY = beam.normal.y,
      nZ = beam.normal.z;
    const R = SCATTER_FREQ_RATIO;
    const re = this.mmode.re;
    const im = this.mmode.im;
    const s = this.sample;
    const classifyAt = sceneClassifier(scene);

    const hasFrame =
      polarFrame !== null &&
      polarFrame.transmission.length === polarFrame.spec.lines * polarFrame.spec.samples;
    const fSpec = polarFrame?.spec;
    const fLines = fSpec?.lines ?? 0;
    const fSamples = fSpec?.samples ?? 0;
    const fTr = polarFrame?.transmission;
    const fTi = polarFrame?.tissue;

    const lookupTransmission = (thetaBeam: number, rBeam: number): number => {
      if (!hasFrame || !fSpec || !fTr) {
        return Math.max(
          TRANSMISSION_FLOOR,
          lineDrop * softTissueTransmission(rBeam, physics.frequencyMHz, harm),
        );
      }
      const lPos = ((thetaBeam + fSpec.sectorRad / 2) / fSpec.sectorRad) * fLines - 0.5;
      const sPos = (rBeam / fSpec.depthCm) * fSamples - 0.5;
      const l0 = Math.max(0, Math.min(fLines - 1, Math.floor(lPos)));
      const l1 = Math.min(fLines - 1, l0 + 1);
      const s0 = Math.max(0, Math.min(fSamples - 1, Math.floor(sPos)));
      const s1 = Math.min(fSamples - 1, s0 + 1);
      const wl = Math.max(0, Math.min(1, lPos - l0));
      const ws = Math.max(0, Math.min(1, sPos - s0));
      const t00 = fTr[l0 * fSamples + s0]!;
      const t10 = fTr[l1 * fSamples + s0]!;
      const t01 = fTr[l0 * fSamples + s1]!;
      const t11 = fTr[l1 * fSamples + s1]!;
      const t0 = t00 + (t10 - t00) * wl;
      const t1 = t01 + (t11 - t01) * wl;
      return Math.max(TRANSMISSION_FLOOR, t0 + (t1 - t0) * ws);
    };

    const mix = { fixed: 1, re: 1, im: 0 };
    for (let si = 0; si < samples; si++) {
      const frac = (si + 0.5) / samples;
      const xCm = p0.xCm + (p1.xCm - p0.xCm) * frac;
      const yCm = p0.yCm + (p1.yCm - p0.yCm) * frac;
      const rBeam = Math.max(0.05, Math.hypot(xCm, yCm));
      const thetaBeam = Math.atan2(xCm, yCm);
      const ct = Math.cos(thetaBeam);
      const sn = Math.sin(thetaBeam);
      const dx = beam.forward.x * ct + beam.lateral.x * sn;
      const dy = beam.forward.y * ct + beam.lateral.y * sn;
      const dz = beam.forward.z * ct + beam.lateral.z * sn;
      const dhx = fwdH.x * ct + latH.x * sn;
      const dhy = fwdH.y * ct + latH.y * sn;
      const dhz = fwdH.z * ct + latH.z * sn;
      const px = ox + beam.forward.x * yCm + beam.lateral.x * xCm;
      const py = oy + beam.forward.y * yCm + beam.lateral.y * xCm;
      const pz = oz + beam.forward.z * yCm + beam.lateral.z * xCm;

      const ri = Math.max(0, Math.min(kFrame.samples - 1, Math.floor(rBeam / drFrameLine)));
      this.ammLatCells[si] = kFrame.lateralCells[ri]!;
      this.ammElevCells[si] = kFrame.elevationCells[ri]!;
      const latCoh = kFrame.lateralCoherent[ri]!;
      const incAt = kFrame.incoherentAt[ri]!;
      const specScaleAt = kFrame.speckleScaleAt[ri]!;

      const li = Math.max(
        0,
        Math.min(
          frameSpec.lines - 1,
          Math.floor(((thetaBeam + frameSpec.sectorRad / 2) / frameSpec.sectorRad) * frameSpec.lines),
        ),
      );
      const steer = steeringGain(Math.fround(sn), ctx.steerKTx, ctx.steerKRx);
      const transmission = lookupTransmission(thetaBeam, rBeam);
      const softR = Math.max(
        TRANSMISSION_FLOOR,
        lineDrop * softTissueTransmission(rBeam, physics.frequencyMHz, harm),
      );

      let liF = 0;
      let siF = 0;
      let frameIsLung = false;
      if (hasFrame && fSpec && fTi && fTi.length === fLines * fSamples) {
        liF = Math.max(
          0,
          Math.min(
            fLines - 1,
            Math.floor(((thetaBeam + fSpec.sectorRad / 2) / fSpec.sectorRad) * fLines),
          ),
        );
        siF = Math.max(0, Math.min(fSamples - 1, Math.floor((rBeam / fSpec.depthCm) * fSamples)));
        frameIsLung = fTi[liF * fSamples + siF] === Tissue.Lung;
      }

      const kind = classifyAt(px, py, pz, s);
      const localIsLung = kind > 0 && s.tissue === Tissue.Lung;

      if (frameIsLung || localIsLung) {
        let foundEntry = false;
        let lungShare = 1;
        let entryR = Math.max(0.4, Math.min(rBeam - 0.15, scene.thorax.chestWall + 0.3));
        let entryT = Math.max(TRANSMISSION_FLOOR, Math.min(transmission, softR));
        let ammLungWall = -1;
        let ammLungSoft = softR;
        let ammLungSeenFluid = false;
        if (hasFrame && fSpec && fTr && fTi && fTi.length === fLines * fSamples) {
          const baseF = liF * fSamples;
          // Same lung-covered share of the active aperture as the B-mode march.
          const half = beamWindowHalfLines(rBeam, fSpec.focusCm, fSpec.sectorRad / fLines, ctx.spatialCompound);
          let body = 0, lung = 0;
          for (let j = Math.max(0, liF - half); j <= Math.min(fLines - 1, liF + half); j++) {
            const t = fTi[j * fSamples + siF]!;
            if (t !== Tissue.None) body++;
            if (t === Tissue.Lung) lung++;
          }
          if (body && frameIsLung) lungShare = lung / body;
          const fSt = polarFrame!.structure;
          const drF = fSpec.depthCm / fSamples;
          const softStepF = Math.exp(-ATTEN_NP_PER_DB * SOFT_TISSUE_ATTEN_DB * fAtten * drF);
          let stF = lineDrop;
          for (let j = 0; j <= siF; j++) {
            const tJ = fTi[baseF + j]!;
            if (tJ === Tissue.None) continue;
            if (tJ === Tissue.Lung) {
              entryR = ((j + 0.5) / fSamples) * fSpec.depthCm;
              const trAtEntry =
                fTr[baseF + j]! > TRANSMISSION_FLOOR
                  ? fTr[baseF + j]!
                  : j > 0
                    ? fTr[baseF + j - 1]!
                    : fTr[baseF + j]!;
              entryT = Math.max(TRANSMISSION_FLOOR, trAtEntry);
              ammLungSoft = stF;
              foundEntry = true;
              break;
            }
            if (tJ === Tissue.Fluid) ammLungSeenFluid = true;
            if (isCardiacStructure(fSt[baseF + j]!) && ammLungWall < 0) {
              ammLungWall = Math.min(1, Math.max(TRANSMISSION_FLOOR, fTr[baseF + j]!) / stF);
            }
            stF = Math.max(TRANSMISSION_FLOOR, stF * softStepF);
          }
        }
        st[si] = Structure.Lung;
        tr[si] = 0;
        ti[si] = Tissue.Lung;
        const ammLungSoftRef =
          ammLungWall > 0 && !ammLungSeenFluid
            ? Math.max(TRANSMISSION_FLOOR, ammLungSoft * ammLungWall)
            : 0;
        const plGain =
          ammLungSoftRef > 0
            ? pleuralBloodEnhanceGain(entryT, ammLungSoftRef, dhz, entryR, focus)
            : 1;
        const revGain =
          ammLungSoftRef > 0 ? Math.sqrt(periBloodEnhanceGain(entryT, ammLungSoftRef, dhz)) : 1;
        if (foundEntry && Math.abs(rBeam - entryR) <= ds * 0.6) {
          const radialCos = Math.abs(segUx * sn + segUy * ct);
          const pleuraScale = Math.max(
            kFrame.smooth / Math.max(1e-6, kFrame.single),
            Math.min(1, radialCos),
          );
          const pleuraLatGain = 1 + (latCoh - 1) * 0.49;
          pleuraEcho(
            ctx,
            li,
            si,
            rBeam,
            entryT,
            0.7,
            1,
            re,
            im,
            steer * pleuraScale * plGain * lungShare,
            pleuraLatGain,
          );
        } else {
          const rLung = Math.max(rBeam, entryR + 0.05);
          lungEcho(
            ctx,
            li,
            si,
            rLung,
            entryR,
            entryT * revGain * lungShare,
            0.5,
            1,
            re,
            im,
            Math.min(entryT, softR),
            lungClutterDecay(rLung, entryR, steer),
            null,
            steer,
            foundEntry,
          );
        }
        continue;
      }

      if (kind === 0) {
        re[si] = 0;
        im[si] = 0;
        st[si] = Structure.None;
        tr[si] = transmission;
        ti[si] = Tissue.None;
        continue;
      }

      const inHeart = kind === 2;
      const tissue = s.tissue;
      const props = TISSUE_PROPS[tissue]!;
      st[si] = s.structure;
      tr[si] = transmission;
      ti[si] = tissue;

      const nd0 = Math.abs(
        inHeart ? s.nx * dhx + s.ny * dhy + s.nz * dhz : s.nx * dx + s.ny * dy + s.nz * dz,
      );
      const nd = tissue === Tissue.Chordae ? cordAlignment(nd0) : nd0;
      let sigma = props.reflect;
      let reflection = props.specular;
      if (tissue === Tissue.Blood && harm) sigma *= BLOOD_HARMONIC_SIGMA;
      let applyMyoIb = false;
      if (tissue === Tissue.Myocardium) {
        if (
          inHeart &&
          ((s.structure >= Structure.LvWallSeptal && s.structure <= Structure.LvApex) ||
            s.structure === Structure.RvWall)
        ) {
          const isLvCompact = s.structure >= Structure.LvWallSeptal && s.structure <= Structure.LvApex;
          let gMyo = wallLook(s, dhx, dhy, dhz, isLvCompact, myoIb, scarDb);
          if (s.structure === Structure.LvWallSeptal && s.transmural > 0.5)
            gMyo = rvSeptalDiffuseGain(gMyo, s.transmural);
          if (s.structure === Structure.RvWall) {
            gMyo = Math.sqrt(gMyo * gMyo + RV_CROSS_FIBRE_POWER * Math.max(0, 1 - nd * nd));
          }
          sigma *= gMyo;
          if (s.structure !== Structure.RvWall) applyMyoIb = true;
          if (scarDb > 0 && s.segment > 0 && s.scar > 0) sigma *= myoScarGain(scarDb, s.scar, s.transmural);
        } else if (
          inHeart &&
          (s.structure === Structure.PapillaryMuscle || s.structure === Structure.RvPapillary)
        ) {
          sigma *= papillaryFibreGain(dhz);
          if (s.structure === Structure.PapillaryMuscle) applyMyoIb = true;
        } else if (
          !inHeart ||
          (s.structure !== Structure.LaWall &&
            s.structure !== Structure.RaWall &&
            s.structure !== Structure.InteratrialSeptum &&
            s.structure !== Structure.PulmonaryVein)
        ) {
          sigma *= MYO_ANISO_FLOOR + (1 - MYO_ANISO_FLOOR) * nd * nd;
        }
      }
      const vascular = tissue === Tissue.VesselWall && s.structure !== Structure.AorticRoot;
      const connective = inHeart && (tissue === Tissue.Valve || vascular || tissue === Tissue.Fibrous);
      const rvWall = s.structure === Structure.RvWall;
      const annulus = s.structure === Structure.MitralAnnulus;
      if (inHeart && (rvWall || tissue === Tissue.Valve || annulus)) {
        let incidence = nd * nd;
        if (s.structure === Structure.MitralPosterior) {
          incidence += mitralInsertionShare(s.mz) * softMitral * (1 - incidence);
        }
        const grazing = Math.max(0, 1 - incidence);
        const g2 = grazing * grazing;
        const avOpenRaw = Math.max(0, Math.min(1, scene.heartPose.state.avOpen));
        const avGrazing =
          s.structure === Structure.AorticValve
            ? AV_GRAZING_DIFFUSE_BOOST *
              ((s.membraneCm ?? 0) > 0
                ? Math.max(AV_CLOSED_GRAZING_FLOOR * g2, avOpenRaw * g2 * g2)
                : avOpenRaw * g2 * g2)
            : 0;
        const mvOpen = Math.max(0, Math.min(1, scene.heartPose.valves.mitral.open));
        const mvGrazing =
          s.structure === Structure.MitralAnterior || s.structure === Structure.MitralPosterior
            ? MV_GRAZING_DIFFUSE_BOOST * Math.max(MV_CLOSED_GRAZING_FLOOR, mvOpen) * g2 * g2
            : 0;
        const tvGrazing = s.structure === Structure.TricuspidValve ? TV_GRAZING_DIFFUSE_BOOST * g2 : 0;
        const pvGrazing = s.structure === Structure.PulmonaryValve ? PV_GRAZING_DIFFUSE_BOOST * g2 : 0;
        sigma *= rvWall
          ? RIGHT_WALL_DIFFUSE + RIGHT_WALL_OBLIQUE * grazing
          : LEAFLET_DIFFUSE_FLOOR +
            (1 - LEAFLET_DIFFUSE_FLOOR) * incidence +
            avGrazing +
            mvGrazing +
            tvGrazing +
            pvGrazing;
        if (s.structure === Structure.MitralPosterior) {
          const openPost =
            smoothstep(0.15, 0.55, mvOpen) * (1 - smoothstep(0.25, 0.45, heart.anatomy.mitral.calcification));
          sigma *= 1 - MV_POST_OPEN_ATTEN * openPost;
        }
        if (annulus) {
          const collar = mitralAnnulusBackscatter(s.sdf, TISSUE_PROPS[Tissue.Myocardium]!.reflect, props.reflect);
          sigma += softMitral * (collar - sigma);
          reflection += softMitral * (MITRAL_ANNULUS_BLOOD_SPECULAR - reflection);
        }
      }
      if (inHeart && tissue === Tissue.Myocardium && (s.structure === Structure.RaWall || s.structure === Structure.LaWall ||
          s.structure === Structure.InteratrialSeptum)) {
        sigma *= atrialDiffuseGain(s.isLaaWall ? Structure.LaAppendage : s.structure, nd * nd);
      }
      if (inHeart && vascular) {
        const vesselInc = GREAT_VESSEL_GRAZING_FLOOR + (1 - GREAT_VESSEL_GRAZING_FLOOR) * (nd * nd);
        if (
          s.structure === Structure.BrachiocephalicArtery ||
          s.structure === Structure.LeftCommonCarotid ||
          s.structure === Structure.LeftSubclavian
        ) {
          sigma *= ARCH_BRANCH_DIFFUSE_SCALE * vesselInc;
          reflection *= ARCH_BRANCH_SPECULAR_SCALE;
        } else if (s.structure === Structure.AorticArch || s.structure === Structure.AscendingAorta) {
          sigma *= GREAT_VESSEL_DIFFUSE_SCALE * vesselInc;
          reflection *= GREAT_VESSEL_SPECULAR_SCALE;
        } else if (s.structure === Structure.PulmonaryArtery || s.structure === Structure.Svc) {
          sigma *= GREAT_VESSEL_DIFFUSE_SCALE;
          reflection *= GREAT_VESSEL_SPECULAR_SCALE;
        }
      }
      if (tissue === Tissue.Pericardium) {
        const periReg = pericardiumRegionalGain(s.mz, scene.heartPose.lengthNow, scene.heartPose.effusion, dhz);
        sigma *= laminarDiffuseGain(nd, PERI_DIFFUSE_FLOOR, PERI_LAMINAR_GAIN) * periReg;
        reflection *= periReg;
      } else if (!inHeart && s.structure === Structure.Diaphragm) {
        sigma *= DIAPHRAGM_DIFFUSE_SCALE * laminarDiffuseGain(nd * nd, PERI_DIFFUSE_FLOOR, DIAPHRAGM_LAMINAR_GAIN);
        reflection = DIAPHRAGM_SPECULAR;
      } else if (inHeart && tissue === Tissue.Chordae) {
        sigma *= CHORD_DIFFUSE_FLOOR + (1 - CHORD_DIFFUSE_FLOOR) * (nd * nd);
      }
      const isLvMyo =
        tissue === Tissue.Myocardium &&
        s.structure >= Structure.LvWallSeptal &&
        s.structure <= Structure.LvApex;
      const het = connective ? HETERO_DB_CARDIAC_FIBROUS : isLvMyo ? lvMyoHeteroDb(myoIb) : heteroDb(tissue);
      let interfaceGain = 1;
      let bundle = 1;
      const wall = (isLvMyo || s.structure === Structure.RvWall) && s.myo && s.myo.u >= 0 ? s.myo : undefined;
      if (het > 0) {
        const wallIb = applyMyoIb
          ? lvWallDisarrayIb(myoIb, heart.lv.ivsd, heart.lv.lvpwd, s.structure === Structure.LvWallSeptal ? 1 : 0)
          : 1;
        let hx = wall ? wall.m[0] : s.mx,
          hy = wall ? wall.m[1] : s.my,
          hz = wall ? wall.m[2] : s.mz;
        if (!wall && isLvMyo) {
          const mn = s.mx * s.nx + s.my * s.ny + s.mz * s.nz;
          const dn = (MYO_SHEET_NORM_SCALE - MYO_SHEET_TANG_SCALE) * mn;
          hx = MYO_SHEET_TANG_SCALE * s.mx + dn * s.nx;
          hy = MYO_SHEET_TANG_SCALE * s.my + dn * s.ny;
          hz = MYO_SHEET_TANG_SCALE * s.mz + dn * s.nz;
        }
        const patch = wall ? wallPatch(s, wallIb, scarDb, latB, latC) : latticeNoise3(
          hx * HETERO_FREQ + HET_X,
          hy * HETERO_FREQ + HET_Y,
          hz * HETERO_FREQ + HET_Z,
          latC,
        );
        if (wall) bundle = myoBundleGain(patch, wallIb);
        let contrastDb = (patch - 0.5) * het + (connective ? FIBROUS_CENTRE_DB : 0);
        let diffuseExtraDb = 0;
        if (tissue === Tissue.Liver) {
          const fine = latticeNoise3(
            hx * LIVER_FINE_FREQ + LIVER_FX,
            hy * LIVER_FINE_FREQ + LIVER_FY,
            hz * LIVER_FINE_FREQ + LIVER_FZ,
            latB,
          );
          contrastDb += (fine - 0.5) * LIVER_FINE_DB;
        } else if (isLvMyo) {
          const fineDb = lvMyoFineDb(myoIb);
          if (fineDb > 0) {
            const fine = latticeNoise3(
              hx * MYO_FINE_FREQ + MYO_FX,
              hy * MYO_FINE_FREQ + MYO_FY,
              hz * MYO_FINE_FREQ + MYO_FZ,
              latB,
            );
            contrastDb += (fine - 0.5) * fineDb;
          }
          const macroDb = lvMyoMacroDb(myoIb);
          if (macroDb > 0) {
            const macro = latticeNoise3(
              hx * MYO_MACRO_FREQ + MYO_MX,
              hy * MYO_MACRO_FREQ + MYO_MY,
              hz * MYO_MACRO_FREQ + MYO_MZ,
              latA,
            );
            diffuseExtraDb += (macro - 0.5) * macroDb;
          }
          const trabDb = lvEndoTrabecularDb(s.transmural, myoIb);
          if (trabDb > 0) {
            const trab = latticeNoise3(
              (wall ? wall.m[0] : s.mx) * MYO_TRABEC_FREQ + MYO_TX,
              (wall ? wall.m[1] : s.my) * MYO_TRABEC_FREQ + MYO_TY,
              (wall ? wall.m[2] : s.mz) * MYO_TRABEC_FREQ + MYO_TZ,
              latC,
            );
            diffuseExtraDb += (trab - 0.5) * trabDb;
          }
        } else if (!inHeart && (tissue === Tissue.Fat || tissue === Tissue.Muscle)) {
          const fascia = latticeNoise3(
            s.mx * FASCIA_LAT_SCALE * FAT_FASCIA_FREQ + FAT_FX,
            s.my * FASCIA_LAT_SCALE * FAT_FASCIA_FREQ + FAT_FY,
            s.mz * FASCIA_DEPTH_SCALE * FAT_FASCIA_FREQ + FAT_FZ,
            latA,
          );
          const fasciaScale = s.structure === Structure.SuperiorMediastinum ? SUP_MEDIAST_FASCIA_SCALE : 1;
          diffuseExtraDb += (fascia - 0.5) * fasciaScale * (tissue === Tissue.Fat ? FAT_FASCIA_DB : MUSCLE_FASCIA_DB);
        }
        const materialGain = Math.pow(10, contrastDb / 20);
        sigma *= Math.pow(10, (contrastDb + diffuseExtraDb) / 20);
        if (applyMyoIb) sigma *= myoDisarrayGain(wallIb, patch, s.transmural);
        if (inHeart && (connective || tissue === Tissue.Myocardium)) interfaceGain = materialGain;
      } else if (applyMyoIb) {
        sigma *= lvWallDisarrayIb(
          myoIb,
          heart.lv.ivsd,
          heart.lv.lvpwd,
          s.structure === Structure.LvWallSeptal ? 1 : 0,
        );
      }
      if (s.extraReflect > 0) {
        sigma +=
          s.extraReflect *
          CALCIUM_GAIN *
          (CALCIUM_BASE +
            CALCIUM_AMP *
              calciumNodule(
                latticeNoise3(
                  s.mx * CALCIUM_FREQ + CAL_X,
                  s.my * CALCIUM_FREQ + CAL_Y,
                  s.mz * CALCIUM_FREQ + CAL_Z,
                  latB,
                ),
              ));
      }
      let specular = 0;
      if (reflection > 0) {
        const sScale = reflection * interfaceGain * SPECULAR_GAIN;
        const effDr = tissue === Tissue.Valve ? drSpecValve : ds;
        const kh = rxK * wallRoughnessCm(tissue, s.structure);
        specular = sScale * wallInterfaceEcho(Math.abs(s.sdf), nd, effDr, kh);
      }
      if (tissue === Tissue.Valve) {
        const nn = inHeart
          ? s.nx * nrmH.x + s.ny * nrmH.y + s.nz * nrmH.z
          : s.nx * nX + s.ny * nY + s.nz * nZ;
        const halfWidth = sliceHalfWidthCm(rBeam);
        const w = s.membraneCm
          ? coaptationWeight(
              s.membraneCm,
              2 * halfWidth,
              nn,
              s.nx * dhx + s.ny * dhy + s.nz * dhz,
              ds,
              rBeam * dTheta,
            )
          : membraneWeight(nn, halfWidth);
        const mitral =
          s.structure === Structure.MitralAnterior || s.structure === Structure.MitralPosterior;
        const diffuseFill = mitral ? w + mitralInsertionShare(s.mz) * (Math.sqrt(w) - w) : w;
        sigma *= diffuseFill;
        specular *= w;
      } else if (tissue === Tissue.Chordae) {
        const w = cordWeight(s.nx * nrmH.x + s.ny * nrmH.y + s.nz * nrmH.z, sliceHalfWidthCm(rBeam));
        sigma *= Math.sqrt(w);
        specular *= w;
      }
      if (tissue === Tissue.Blood && (ctx.secLa > 0 || ctx.secLv > 0)) {
        const hf = heart.frame;
        const dpx = px - hf.origin.x;
        const dpy = py - hf.origin.y;
        const dpz = pz - hf.origin.z;
        const hx = dpx * hf.ex.x + dpy * hf.ex.y + dpz * hf.ex.z;
        const hy = dpx * hf.ey.x + dpy * hf.ey.y + dpz * hf.ey.z;
        const hz = dpx * hf.ez.x + dpy * hf.ez.y + dpz * hf.ez.z;
        let sec = 0;
        if (s.structure === Structure.LaCavity) sec = ctx.secLa;
        else if (s.structure === Structure.LaAppendage) sec = Math.min(1, ctx.secLa * SEC_LAA_BOOST);
        else if (s.structure === Structure.LvCavity && ctx.secLv > 0) {
          const lvApex = (hz - scene.heartPose.zAnn) / Math.max(1, scene.heartPose.lengthNow);
          sec = ctx.secLv * (0.2 + 0.8 * Math.max(0, Math.min(1, lvApex / 0.75)));
        }
        if (sec > 0) {
          const mv = scene.heartPose.valves.mitral;
          const dmx = hx - scene.heartPose.swingX - mv.cx;
          const dmy = hy - mv.cy;
          const dmz = s.structure === Structure.LvCavity ? 0 : hz - scene.heartPose.zAnn;
          const keep = secOrificeKeep(ctx.secShear, dmx * dmx + dmy * dmy + dmz * dmz);
          const sx = hx * SEC_FREQ + ctx.secShift * SEC_DRIFT_X;
          const sy = hy * SEC_FREQ - ctx.secShift * SEC_DRIFT_Y;
          const sz = hz * SEC_FREQ;
          const swirl =
            0.5 +
            0.5 *
              Math.sin(sx + 0.85 * Math.cos(sy * 1.15 + sz * 0.75)) *
              Math.cos(sy * 0.9 - 0.75 * Math.sin(sz * 1.1 - sx * 0.65));
          sigma += sec * keep * SEC_GAIN * (SEC_BASE_FLOOR + (1 - SEC_BASE_FLOOR) * swirl * swirl);
        }
      }
      if (
        tissue === Tissue.Myocardium &&
        s.structure !== Structure.LaWall &&
        s.structure !== Structure.RaWall &&
        s.structure !== Structure.InteratrialSeptum &&
        s.structure !== Structure.PulmonaryVein
      ) {
        const segId = s.segment;
        const segMotion =
          segId >= 1 && segId <= 17 && heart.regionalMeanFrac > 0
            ? Math.min(1, heart.segAmp[segId] ?? 1)
            : 1;
        const isLvWall = s.structure >= Structure.LvWallSeptal && s.structure <= Structure.LvApex;
        sigma *= myoCvibGain(scene.heartPose.state.contraction, segMotion * (isLvWall ? myoCvibAniso(dhz) : 1));
        if (isLvWall) sigma *= lvApicalSheetGain(dhz);
      }
      const fg = focusingGain(rBeam, focus) * steer;
      sigma *= fg;
      specular *= fg;

      const isLaWallAmm = s.structure === Structure.LaWall;
      const isPeriTarget =
        tissue === Tissue.Pericardium ||
        s.structure === Structure.PericardialFat ||
        s.structure === Structure.PosteriorMediastinum ||
        s.structure === Structure.DescendingAorta;
      let trAmmEcho = transmission;
      if (isLvMyo || isLaWallAmm || isPeriTarget) {
        let ammWall = -1;
        let softAtAmm = softR;
        let ammSeenFluid = false;
        if (hasFrame && fSpec && fTr && fTi && fTi.length === fLines * fSamples) {
          const baseF = liF * fSamples;
          const fSt = polarFrame!.structure;
          const drF = fSpec.depthCm / fSamples;
          const softStepF = Math.exp(-ATTEN_NP_PER_DB * SOFT_TISSUE_ATTEN_DB * fAtten * drF);
          let stF = lineDrop;
          for (let j = 0; j <= siF; j++) {
            const tJ = fTi[baseF + j]!;
            if (tJ === Tissue.None) continue;
            if (j < siF && tJ === Tissue.Fluid) ammSeenFluid = true;
            if (isCardiacStructure(fSt[baseF + j]!) && ammWall < 0) {
              ammWall = Math.min(1, Math.max(TRANSMISSION_FLOOR, fTr[baseF + j]!) / stF);
            }
            softAtAmm = stF;
            stF = Math.max(TRANSMISSION_FLOOR, stF * softStepF);
          }
        }
        if (isLvMyo) {
          const softRefAmm = Math.max(
            TRANSMISSION_FLOOR,
            ammWall > 0 ? softAtAmm * ammWall : softAtAmm,
          );
          trAmmEcho = transmission * lvBloodEnhanceGain(transmission, softRefAmm, dhz);
        } else if (isLaWallAmm && ammWall > 0 && !ammSeenFluid) {
          const softRefAmm = Math.max(TRANSMISSION_FLOOR, softAtAmm * ammWall);
          trAmmEcho = transmission * lvBloodEnhanceGain(transmission, softRefAmm, dhz);
        } else if (isPeriTarget && ammWall > 0 && !ammSeenFluid) {
          const softRefAmm = Math.max(TRANSMISSION_FLOOR, softAtAmm * ammWall);
          trAmmEcho = transmission * periBloodEnhanceGain(transmission, softRefAmm, dhz);
        }
      }

      if (harm) trAmmEcho *= harmonicEchoGain(transmission / lineDrop, rBeam, ctx.spec.focusCm, physics.frequencyMHz);
      const parenchyma = tissue === Tissue.Myocardium || tissue === Tissue.Muscle;
      if (parenchyma) {
        const gScale = isLvMyo ? lvMyoGrainScale(myoIb) : 1;
        line.grainScale[si] =
          sigma * GRAIN_GAIN * gScale * bundle * trAmmEcho * kFrame.smooth * latCoh * specScaleAt;
        line.grainCells[si] = props.grain;
      }

      if (wall) {
        this.mmode.setWallMaterial(si, wall.m);
      } else {
        const a = inHeart ? line.heartAxes : line.torsoAxes;
        line.along[si] = inHeart ? NaN : s.mx * a[0]! + s.my * a[1]! + s.mz * a[2]!;
        line.across[si] = (s.mx * a[3]! + s.my * a[4]! + s.mz * a[5]!) * this.ammLatCells[si]!;
        line.elevation[si] =
          (s.mx * a[6]! + s.my * a[7]! + s.mz * a[8]!) * this.ammElevCells[si]! +
          (tissue === Tissue.Blood ? line.bloodCells : 0);
      }
      line.sigma[si] = sigma * incAt * trAmmEcho;

      const specScale = tissue === Tissue.Valve ? specValveScale : kFrame.specular;
      let sRe = specular * specScale * latCoh * trAmmEcho;
      let sIm = 0;
      if (clutter > 0) {
        const cm = chestWallClutter(ctx, li, rBeam) * Math.min(transmission, softR);
        if (cm > 0) {
          mix.fixed = 1;
          mix.re = 1;
          mix.im = 0;
          const isBlood = tissue === Tissue.Blood;
          const nf = 1 - smoothstep(7, 9, rBeam);
          if (isBlood && mPulse !== 0 && nf > 0) {
            lvWallClutterMix(mPulse * 0.55 + rBeam * 2.1, 0.72 * nf, mix);
          }
          const cx = ox * CLUTTER_FREQ + li * CLUTTER_LINE_FREQ;
          const cy = oy * CLUTTER_FREQ + oz * CLUTTER_FREQ;
          const cz = rBeam * SCATTER_FREQ;
          const sx = mPulse * nf * (isBlood ? 0.34 : 0.18);
          const sy = mPulse * nf * (isBlood ? 0.23 : 0.12);
          const ar = latticeNoise3(cx + CLUTTER_RE_A_X + sx, cy + sy, cz, latA) - 0.5;
          const ai = latticeNoise3(cx + CIA_X + sx, cy + CIA_Y + sy, cz + CIA_Z, latC) - 0.5;
          const br = latticeNoise3(cx * R + CRB_X + sx, cy + CRB_Y + sy, cz * R, latB) - 0.5;
          const bi = latticeNoise3(cx * R + CIB_X + sx, cy + CIB_Y + sy, cz * R + CIB_Z, latA) - 0.5;
          const cr = (mix.fixed * ar + mix.re * br - mix.im * bi) * PHASOR_NORM;
          const ci = (mix.fixed * ai + mix.im * br + mix.re * bi) * PHASOR_NORM;
          sRe += cm * cr * incAxial;
          sIm += cm * ci * incAxial;
        }
      }
      const ringDown =
        rBeam < RINGDOWN_CM
          ? transducerRingdown(rBeam) *
            ringdownMod(harm ? 1 : 0, ctx.spec.lines > 1 ? (li / (ctx.spec.lines - 1)) * 2 - 1 : 0)
          : 0;
      if (ringDown > 0) sRe += ringDown * kFrame.smooth * latCoh * transmission;

      re[si] = sRe;
      im[si] = sIm;
    }

    synthesizeMmodeLine(this.mmode, ctx, ammK, spanCm, samples, st, ti, amp);
  }

  private prepare(scene: Scene, beam: BeamFrame, spec: PolarFrameSpec): LineContext {
    const { heart, physics } = scene;
    const f = physics.frequencyMHz;
    const harm = physics.harmonics;
    const hf = heart.frame;
    const sec = secNow(
      physics.secLa ?? 0,
      physics.secLv ?? 0,
      scene.heartPose.state.mitralFlowMlps,
      scene.heartPose.state.aorticFlowMlps,
    );
    return {
      scene,
      beam,
      spec,
      dr: spec.depthCm / spec.samples,
      fAtten: attenuationFrequencyMHz(f, harm),
      seed: physics.seed,
      harm,
      wallSource: this.tmpAmp,
      clutter:
        (physics.clutterLevel * 2.5 + physics.windowAttenuation * 0.8) *
        (harm ? 0.35 : 1) *
        Math.sqrt(2.5 / f),
      windowAttenuation: physics.windowAttenuation,
      contact: beam.contact,
      fwdH: torsoToHeartDir(hf, beam.forward),
      latH: torsoToHeartDir(hf, beam.lateral),
      nrmH: torsoToHeartDir(hf, beam.normal),
      bloodShift: bloodDrift(physics),
      speckleClock: sceneSpeckleClock(scene),
      secShift: physics.secShift ?? 0,
      spatialCompound: Math.max(0, Math.min(1, physics.spatialCompound ?? 0)),
      secLa: sec.secLa,
      secLv: sec.secLv,
      secShear: sec.shear,
      steerKTx: elementPhaseK(f, f),
      steerKRx: elementPhaseK(harm ? 2 * f : f, f),
      ...speckleLattices(physics.seed),
      line: null,
    };
  }

  private renderLine(
    ctx: LineContext,
    theta: number,
    li: number,
    base: number,
    re: Float32Array,
    im: Float32Array,
    st: Uint8Array,
    tr: Float32Array,
    ti: Uint8Array,
    atten: Float32Array | null = null,
    sg: Uint8Array | null = null,
    clutRe: Float32Array | null = null,
    clutIm: Float32Array | null = null,
    heartFlag: Uint8Array | null = null,
    framePsf: PsfKernels | null = null,
    mineral: Float32Array | null = null,
  ): void {
    const {
      beam,
      spec,
      dr,
      fAtten,
      seed,
      harm,
      clutter,
      contact,
      fwdH,
      latH,
      nrmH,
      latA,
      latB,
      latC,
      line,
    } = ctx;
    // M-mode line scales (decision 84); a frame line uses 1, which leaves its arithmetic unchanged
    const lk = line ? line.kernels : null;
    const incAxial = lk ? lk.incoherentAxial : 1;
    const mPulse = line ? line.bloodCells / BLOOD_DECORRELATION_CELLS : 0;
    const drSpecValve = lk ? Math.max(dr, Math.min(lk.frameDr, 0.055)) : dr;
    const specValveScale = lk
      ? drSpecValve > dr
        ? lk.specular * Math.min(1, (dr / drSpecValve) * 1.45)
        : lk.specular
      : 1;
    const { heart } = ctx.scene;
    // Hoist loop-invariant near-field ring-down modulation for this scanline (1:1 with GLSL Pass B)
    const ringdownScale = ringdownMod(
      harm ? 1 : 0,
      ctx.spec.lines > 1 ? (li / (ctx.spec.lines - 1)) * 2 - 1 : 0,
    );
    // the elements' directivity as this line is steered, from the angle the GPU reads packed in float (acoustics.ts)
    const steer = steeringGain(Math.fround(Math.sin(theta)), ctx.steerKTx, ctx.steerKRx);
    // the LV myocardium's backscatter over normal, as an amplitude (decision 267)
    const myoIb = Math.pow(10, heart.anatomy.lv.myocardialBackscatterDb / 20);
    // chronic infarct scar over normal myocardium, in dB at a full scar share (TissueSample.scar)
    const scarDb = heart.anatomy.lv.scarBackscatterDb;
    const softMitral = softMitralAnnulusShare(heart.anatomy.mitral.calcification);
    const s = this.sample;
    const s2 = this.sample2;
    const acA = this.acA;
    const acB = this.acB;
    const samples = spec.samples;
    const nElev = spec.elevationSamples;
    const calcified = heart.anatomy.aorticValve.calcification > 0 || heart.anatomy.mitral.calcification > 0;
    const focus = spec.focusCm;
    // compounding looks of a frame (decision 145); an M-mode line has one
    const looks = line ? 1 : this.active.looks;
    // point scatterers anchored in tissue (decision 351): the wavenumber of the received echo and the line spacing
    const field = line ? undefined : this.active.scatterers;
    const kWave = field
      ? field.wavenumber(ctx.scene.physics.frequencyMHz, ctx.scene.physics.harmonics)
      : 0;
    const dTheta = spec.sectorRad / spec.lines;
    const ph = this.phasor;
    const nFrame = spec.lines * samples;
    const ox = beam.origin.x,
      oy = beam.origin.y,
      oz = beam.origin.z;
    const ct = Math.cos(theta),
      sn = Math.sin(theta);
    const dx = beam.forward.x * ct + beam.lateral.x * sn;
    const dy = beam.forward.y * ct + beam.lateral.y * sn;
    const dz = beam.forward.z * ct + beam.lateral.z * sn;
    const dhx = fwdH.x * ct + latH.x * sn,
      dhy = fwdH.y * ct + latH.y * sn,
      dhz = fwdH.z * ct + latH.z * sn;
    // Multi-angle spatial compounding (SonoCT-style): ±14°·sc virtual steered beams in the scan plane
    // The registered root axis is shared with the native ascending-aorta junction on both backends.
    const rootAxis = ctx.scene.heartPose.aorta.joinAxis;
    const alongRoot = dhx * rootAxis.x + dhy * rootAxis.y + dhz * rootAxis.z;
    const endOn = smoothstep(0.5, 0.75, alongRoot * alongRoot);
    const sc = line ? 0 : ctx.spatialCompound;
    const scAlpha = sc * COMPOUND_STEER_RAD;
    const scCos = Math.cos(scAlpha);
    const scSin = Math.sin(scAlpha);
    const pxT = -beam.forward.x * sn + beam.lateral.x * ct;
    const pyT = -beam.forward.y * sn + beam.lateral.y * ct;
    const pzT = -beam.forward.z * sn + beam.lateral.z * ct;
    const dxP = dx * scCos + pxT * scSin,
      dyP = dy * scCos + pyT * scSin,
      dzP = dz * scCos + pzT * scSin;
    const dxM = dx * scCos - pxT * scSin,
      dyM = dy * scCos - pyT * scSin,
      dzM = dz * scCos - pzT * scSin;
    const pxH = -fwdH.x * sn + latH.x * ct;
    const pyH = -fwdH.y * sn + latH.y * ct;
    const pzH = -fwdH.z * sn + latH.z * ct;
    const dhxP = dhx * scCos + pxH * scSin,
      dhyP = dhy * scCos + pyH * scSin,
      dhzP = dhz * scCos + pzH * scSin;
    const dhxM = dhx * scCos - pxH * scSin,
      dhyM = dhy * scCos - pyH * scSin,
      dhzM = dhz * scCos - pzH * scSin;
    const nX = beam.normal.x,
      nY = beam.normal.y,
      nZ = beam.normal.z;
    const R = SCATTER_FREQ_RATIO;
    const lineDrop = contactCoupling(contact);
    let transmission = lineDrop;
    // what the line would transmit through average soft tissue: the chest-wall reverberation reaches each depth through
    // the wall, not through the tissue on the beam's axis (decision 263)
    let softTransmission = lineDrop;
    // the chest wall's reverberation at the heart's surface over the soft-tissue loss there: −1 until the line reaches it
    // Signed wall travel along this ray, measured against the same 3D material point at rest.
    const emitter = torsoToHeart(heart.frame, beam.origin);
    const emitterRange = emitter.x * dhx + emitter.y * dhy + emitter.z * dhz;
    // Analytic myocardial z is relative to the apex.
    const materialZOrigin = heart.lv.lengthCm;
    const rxK = wavenumberRadPerCm(ctx.scene.physics.frequencyMHz, harm);
    const lensSigmaRatio = ELEVATION_SIGMA_PER_HALF_WIDTH * (harm ? HARMONIC_ELEVATION_WIDTH_SCALE : 1);
    const wallPhasePerCm = 2 * rxK;
    let lastLvWall = -1, wallPhase = 0;
    const mix = { fixed: 1, re: 1, im: 0 };
    let clutterRe = 0, clutterIm = 0;
    function sampleClutter(cx: number, cy: number, cz: number, sx: number, sy: number, sz: number) {
      const ar = latticeNoise3(cx + CLUTTER_RE_A_X + sx, cy + sy, cz + sz, latA) - 0.5;
      const ai = latticeNoise3(cx + CIA_X + sx, cy + CIA_Y + sy, cz + CIA_Z + sz, latC) - 0.5;
      const br = latticeNoise3(cx * R + CRB_X + sx, cy + CRB_Y + sy, cz * R + sz, latB) - 0.5;
      const bi = latticeNoise3(cx * R + CIB_X + sx, cy + CIB_Y + sy, cz * R + CIB_Z + sz, latA) - 0.5;
      clutterRe = (mix.fixed * ar + mix.re * br - mix.im * bi) * PHASOR_NORM;
      clutterIm = (mix.fixed * ai + mix.im * br + mix.re * bi) * PHASOR_NORM;
    }
    let clutterWall = -1;
    let seenFluid = false;
    let lungEntryR = -1;
    let lungEntryT = 0;
    let lungEntryShare = 1;
    let lungRampSpan = 0.2;
    let lungPlGain = 1;
    let lungRevGain = 1;
    let lungCoherence = 1;
    let lungEntryEchoM = 1;
    let dead = false;
    /** Classify a torso point into `q`: 0 outside the body, 1 thorax, 2 heart (anterior lung wins over the heart). */
    const classifyAt = sceneClassifier(ctx.scene);
    /** Incoherent backscatter σ and coherent specular echo of a classified sample, before attenuation. */
    const acoustic = (
      q: TissueSample,
      inH: boolean,
      centralPlane: boolean,
      range: number,
      a: { sigma: number; spec: number; bundle: number },
    ): void => {
      a.bundle = 1;
      const props = TISSUE_PROPS[q.tissue]!;
      const nd0 = Math.abs(
        inH ? q.nx * dhx + q.ny * dhy + q.nz * dhz : q.nx * dx + q.ny * dy + q.nz * dz,
      );
      // a cord's sample carries its axis: it reflects with the beam across it (decision 227)
      const nd = q.tissue === Tissue.Chordae ? cordAlignment(nd0) : nd0;
      let ndP = nd;
      let ndM = nd;
      if (sc > 0) {
        const ndP0 = Math.abs(
          inH ? q.nx * dhxP + q.ny * dhyP + q.nz * dhzP : q.nx * dxP + q.ny * dyP + q.nz * dzP,
        );
        const ndM0 = Math.abs(
          inH ? q.nx * dhxM + q.ny * dhyM + q.nz * dhzM : q.nx * dxM + q.ny * dyM + q.nz * dzM,
        );
        ndP = q.tissue === Tissue.Chordae ? cordAlignment(ndP0) : ndP0;
        ndM = q.tissue === Tissue.Chordae ? cordAlignment(ndM0) : ndM0;
      }
      const cardiacB = inH;
      let sigma = props.reflect;
      let reflection = props.specular;
      let applyMyoIb = false;
      if (q.tissue === Tissue.Blood && harm) sigma *= BLOOD_HARMONIC_SIGMA;
      if (q.tissue === Tissue.Myocardium) {
        if (
          inH &&
          ((q.structure >= Structure.LvWallSeptal && q.structure <= Structure.LvApex) ||
            q.structure === Structure.RvWall)
        ) {
          const isLvCompact = q.structure >= Structure.LvWallSeptal && q.structure <= Structure.LvApex;
          let gMyo = wallLook(q, dhx, dhy, dhz, isLvCompact, myoIb, scarDb);
          if (sc > 0) {
            gMyo = 0.5 * gMyo + 0.25 * wallLook(q, dhxP, dhyP, dhzP, isLvCompact, myoIb, scarDb)
              + 0.25 * wallLook(q, dhxM, dhyM, dhzM, isLvCompact, myoIb, scarDb);
          }
          if (q.structure === Structure.LvWallSeptal && q.transmural > 0.5)
            gMyo = rvSeptalDiffuseGain(gMyo, q.transmural);
          if (q.structure === Structure.RvWall) {
            const incidence = sc > 0 ? 0.5 * nd * nd + 0.25 * (ndP * ndP + ndM * ndM) : nd * nd;
            gMyo = Math.sqrt(gMyo * gMyo + RV_CROSS_FIBRE_POWER * Math.max(0, 1 - incidence));
          }
          sigma *= gMyo;
          if (q.structure !== Structure.RvWall) applyMyoIb = true;
          // old infarct: the fibrotic, akinetic compact myocardium scatters more (only its reflectivity changes)
          if (scarDb > 0 && q.segment > 0 && q.scar > 0) sigma *= myoScarGain(scarDb, q.scar, q.transmural);
        } else if (
          inH &&
          (q.structure === Structure.PapillaryMuscle || q.structure === Structure.RvPapillary)
        ) {
          let gPap = papillaryFibreGain(dhz);
          if (sc > 0) {
            gPap =
              0.5 * gPap +
              0.25 * papillaryFibreGain(dhzP) +
              0.25 * papillaryFibreGain(dhzM);
          }
          sigma *= gPap;
          if (q.structure === Structure.PapillaryMuscle) applyMyoIb = true;
        } else if (
          !inH ||
          (q.structure !== Structure.LaWall &&
            q.structure !== Structure.RaWall &&
            q.structure !== Structure.InteratrialSeptum &&
            q.structure !== Structure.PulmonaryVein)
        ) {
          const nd2 = sc > 0 ? 0.5 * nd * nd + 0.25 * ndP * ndP + 0.25 * ndM * ndM : nd * nd;
          sigma *= MYO_ANISO_FLOOR + (1 - MYO_ANISO_FLOOR) * nd2;
        }
      }
      // The PLAX root caliper locates lumen edges by displayed brightness within AorticRoot.
      const vascular = q.tissue === Tissue.VesselWall && q.structure !== Structure.AorticRoot;
      const connective = cardiacB && (q.tissue === Tissue.Valve || vascular || q.tissue === Tissue.Fibrous);
      const rvWall = q.structure === Structure.RvWall;
      const annulus = q.structure === Structure.MitralAnnulus;
      if (cardiacB && (rvWall || q.tissue === Tissue.Valve || annulus)) {
        let incidence = sc > 0 ? 0.5 * nd * nd + 0.25 * (ndP * ndP + ndM * ndM) : nd * nd;
        if (q.structure === Structure.MitralPosterior) {
          incidence += mitralInsertionShare(q.mz) * softMitral * (1 - incidence);
        }
        const grazing = Math.max(0, 1 - incidence);
        const g2 = grazing * grazing;
        const avOpenRaw = Math.max(0, Math.min(1, ctx.scene.heartPose.state.avOpen));
        const avGrazing =
          centralPlane && q.structure === Structure.AorticValve
            ? AV_GRAZING_DIFFUSE_BOOST *
              ((q.membraneCm ?? 0) > 0
                ? Math.max(AV_CLOSED_GRAZING_FLOOR * g2, avOpenRaw * g2 * g2)
                : avOpenRaw * g2 * g2)
            : 0;
        const mvOpen = Math.max(0, Math.min(1, ctx.scene.heartPose.valves.mitral.open));
        const mvGrazing =
          centralPlane &&
          (q.structure === Structure.MitralAnterior || q.structure === Structure.MitralPosterior)
            ? MV_GRAZING_DIFFUSE_BOOST * Math.max(MV_CLOSED_GRAZING_FLOOR, mvOpen) * g2 * g2
            : 0;
        const tvGrazing =
          centralPlane && q.structure === Structure.TricuspidValve ? TV_GRAZING_DIFFUSE_BOOST * g2 : 0;
        const pvGrazing =
          centralPlane && q.structure === Structure.PulmonaryValve ? PV_GRAZING_DIFFUSE_BOOST * g2 : 0;
        sigma *= rvWall
          ? RIGHT_WALL_DIFFUSE + RIGHT_WALL_OBLIQUE * grazing
          : LEAFLET_DIFFUSE_FLOOR +
            (1 - LEAFLET_DIFFUSE_FLOOR) * incidence +
            avGrazing +
            mvGrazing +
            tvGrazing +
            pvGrazing;
        if (centralPlane && q.structure === Structure.MitralPosterior) {
          const openPost =
            smoothstep(0.15, 0.55, mvOpen) *
            (1 - smoothstep(0.25, 0.45, ctx.scene.heart.anatomy.mitral.calcification));
          sigma *= 1 - MV_POST_OPEN_ATTEN * openPost;
        }
        if (annulus) {
          const collar = mitralAnnulusBackscatter(q.sdf, TISSUE_PROPS[Tissue.Myocardium]!.reflect, props.reflect);
          sigma += softMitral * (collar - sigma);
          reflection += softMitral * (MITRAL_ANNULUS_BLOOD_SPECULAR - reflection);
        }
      }
      if (cardiacB && q.tissue === Tissue.Myocardium && (q.structure === Structure.RaWall || q.structure === Structure.LaWall ||
          q.structure === Structure.InteratrialSeptum)) {
        const incidence = sc > 0 ? 0.5 * nd * nd + 0.25 * (ndP * ndP + ndM * ndM) : nd * nd;
        sigma *= atrialDiffuseGain(q.isLaaWall ? Structure.LaAppendage : q.structure, incidence);
      }
      if (cardiacB && vascular) {
        const incidence = sc > 0 ? 0.5 * nd * nd + 0.25 * (ndP * ndP + ndM * ndM) : nd * nd;
        const vesselInc = GREAT_VESSEL_GRAZING_FLOOR + (1 - GREAT_VESSEL_GRAZING_FLOOR) * incidence;
        if (
          q.structure === Structure.BrachiocephalicArtery ||
          q.structure === Structure.LeftCommonCarotid ||
          q.structure === Structure.LeftSubclavian
        ) {
          sigma *= ARCH_BRANCH_DIFFUSE_SCALE * vesselInc;
          reflection *= ARCH_BRANCH_SPECULAR_SCALE;
        } else if (q.structure === Structure.AorticArch || q.structure === Structure.AscendingAorta) {
          sigma *= GREAT_VESSEL_DIFFUSE_SCALE * vesselInc;
          reflection *= GREAT_VESSEL_SPECULAR_SCALE;
        } else if (q.structure === Structure.PulmonaryArtery || q.structure === Structure.Svc) {
          sigma *= GREAT_VESSEL_DIFFUSE_SCALE;
          reflection *= GREAT_VESSEL_SPECULAR_SCALE;
        }
      }
      if (q.tissue === Tissue.Pericardium) {
        const incidence = sc > 0 ? 0.5 * nd * nd + 0.25 * (ndP * ndP + ndM * ndM) : nd * nd;
        const periReg = pericardiumRegionalGain(q.mz, ctx.scene.heartPose.lengthNow, ctx.scene.heartPose.effusion, dhz);
        sigma *= laminarDiffuseGain(Math.sqrt(incidence), PERI_DIFFUSE_FLOOR, PERI_LAMINAR_GAIN) * periReg;
        reflection *= periReg;
      } else if (!inH && q.structure === Structure.Diaphragm) {
        const incidence = sc > 0 ? 0.5 * nd * nd + 0.25 * (ndP * ndP + ndM * ndM) : nd * nd;
        sigma *= DIAPHRAGM_DIFFUSE_SCALE * laminarDiffuseGain(incidence, PERI_DIFFUSE_FLOOR, DIAPHRAGM_LAMINAR_GAIN);
        reflection = DIAPHRAGM_SPECULAR;
      } else if (cardiacB && q.tissue === Tissue.Chordae) {
        const incidence = sc > 0 ? 0.5 * nd * nd + 0.25 * (ndP * ndP + ndM * ndM) : nd * nd;
        sigma *= CHORD_DIFFUSE_FLOOR + (1 - CHORD_DIFFUSE_FLOOR) * incidence;
      }
      const isLvMyo =
        q.tissue === Tissue.Myocardium &&
        q.structure >= Structure.LvWallSeptal &&
        q.structure <= Structure.LvApex;
      const het = connective ? HETERO_DB_CARDIAC_FIBROUS : isLvMyo ? lvMyoHeteroDb(myoIb) : heteroDb(q.tissue);
      let interfaceGain = 1;
      if (het > 0) {
        // Use the existing material patch for both tissue brightness and its reflection. The
        // angular law and distance tent still locate the echo. Additive calcium stays independent.
        const wall = (isLvMyo || q.structure === Structure.RvWall) && q.myo && q.myo.u >= 0 ? q.myo : undefined;
        const wallIb = applyMyoIb
          ? lvWallDisarrayIb(myoIb, heart.lv.ivsd, heart.lv.lvpwd, q.structure === Structure.LvWallSeptal ? 1 : 0)
          : 1;
        let hx = wall ? wall.m[0] : q.mx,
          hy = wall ? wall.m[1] : q.my,
          hz = wall ? wall.m[2] : q.mz;
        if (!wall && isLvMyo) {
          const mn = q.mx * q.nx + q.my * q.ny + q.mz * q.nz;
          const dn = (MYO_SHEET_NORM_SCALE - MYO_SHEET_TANG_SCALE) * mn;
          hx = MYO_SHEET_TANG_SCALE * q.mx + dn * q.nx;
          hy = MYO_SHEET_TANG_SCALE * q.my + dn * q.ny;
          hz = MYO_SHEET_TANG_SCALE * q.mz + dn * q.nz;
        }
        const patch = wall ? wallPatch(q, wallIb, scarDb, latB, latC) : latticeNoise3(
          hx * HETERO_FREQ + HET_X,
          hy * HETERO_FREQ + HET_Y,
          hz * HETERO_FREQ + HET_Z,
          latC,
        );
        if (wall) a.bundle = myoBundleGain(patch, wallIb);
        let contrastDb = (patch - 0.5) * het + (connective ? FIBROUS_CENTRE_DB : 0);
        let diffuseExtraDb = 0;
        if (q.tissue === Tissue.Liver) {
          const fine = latticeNoise3(
            hx * LIVER_FINE_FREQ + LIVER_FX,
            hy * LIVER_FINE_FREQ + LIVER_FY,
            hz * LIVER_FINE_FREQ + LIVER_FZ,
            latB,
          );
          contrastDb += (fine - 0.5) * LIVER_FINE_DB;
        } else if (isLvMyo) {
          const fineDb = lvMyoFineDb(myoIb);
          if (fineDb > 0) {
            const fine = latticeNoise3(
              hx * MYO_FINE_FREQ + MYO_FX,
              hy * MYO_FINE_FREQ + MYO_FY,
              hz * MYO_FINE_FREQ + MYO_FZ,
              latB,
            );
            contrastDb += (fine - 0.5) * fineDb;
          }
          const macroDb = lvMyoMacroDb(myoIb);
          if (macroDb > 0) {
            const macro = latticeNoise3(
              hx * MYO_MACRO_FREQ + MYO_MX,
              hy * MYO_MACRO_FREQ + MYO_MY,
              hz * MYO_MACRO_FREQ + MYO_MZ,
              latA,
            );
            diffuseExtraDb += (macro - 0.5) * macroDb;
          }
          const trabDb = lvEndoTrabecularDb(q.transmural, myoIb);
          if (trabDb > 0) {
            const trab = latticeNoise3(
              (wall ? wall.m[0] : q.mx) * MYO_TRABEC_FREQ + MYO_TX,
              (wall ? wall.m[1] : q.my) * MYO_TRABEC_FREQ + MYO_TY,
              (wall ? wall.m[2] : q.mz) * MYO_TRABEC_FREQ + MYO_TZ,
              latC,
            );
            diffuseExtraDb += (trab - 0.5) * trabDb;
          }
        } else if (!inH && (q.tissue === Tissue.Fat || q.tissue === Tissue.Muscle)) {
          const fascia = latticeNoise3(
            q.mx * FASCIA_LAT_SCALE * FAT_FASCIA_FREQ + FAT_FX,
            q.my * FASCIA_LAT_SCALE * FAT_FASCIA_FREQ + FAT_FY,
            q.mz * FASCIA_DEPTH_SCALE * FAT_FASCIA_FREQ + FAT_FZ,
            latA,
          );
          const fasciaScale = q.structure === Structure.SuperiorMediastinum ? SUP_MEDIAST_FASCIA_SCALE : 1;
          diffuseExtraDb += (fascia - 0.5) * fasciaScale * (q.tissue === Tissue.Fat ? FAT_FASCIA_DB : MUSCLE_FASCIA_DB);
        }
        const materialGain = Math.pow(10, contrastDb / 20);
        sigma *= Math.pow(10, (contrastDb + diffuseExtraDb) / 20);
        if (applyMyoIb) sigma *= myoDisarrayGain(wallIb, patch, q.transmural);
        if (cardiacB && (connective || q.tissue === Tissue.Myocardium)) interfaceGain = materialGain;
      } else if (applyMyoIb) {
        sigma *= lvWallDisarrayIb(
          myoIb,
          heart.lv.ivsd,
          heart.lv.lvpwd,
          q.structure === Structure.LvWallSeptal ? 1 : 0,
        );
      }
      if (q.extraReflect > 0) {
        const calcRamp =
          line && q.structure === Structure.AorticValve
            ? smoothstep(0.15, 0.35, q.extraReflect)
            : 0;
        const calcGain = CALCIUM_GAIN * (1 - 0.44 * calcRamp);
        // Unresolved cusp nodules add incoherently. Convert their visible scattering
        // power fraction to RMS pressure, independently of the mineral path.
        const cusp = !line && q.structure === Structure.AorticValve && (q.membraneCm ?? 0) > 0;
        const strength = cusp ? Math.sqrt(q.extraReflect) : q.extraReflect;
        sigma +=
          strength *
          calcGain *
          (CALCIUM_BASE +
            CALCIUM_AMP *
              calciumNodule(
                latticeNoise3(
                  q.mx * CALCIUM_FREQ + CAL_X,
                  q.my * CALCIUM_FREQ + CAL_Y,
                  q.mz * CALCIUM_FREQ + CAL_Z,
                  latB,
                ),
              ));
      }
      let specular = 0;
      if (reflection > 0) {
        const useCore = !line && q.thinCm &&
          (q.structure === Structure.MitralAnterior || q.structure === Structure.MitralPosterior);
        const absSdf = Math.abs(useCore ? q.sheetGap! : q.sdf);
        // The interface tent is calibrated for samples inside the face.
        // Mitral support also samples its outer half. Count the tent once.
        const bothSides = useCore && q.sheetGap! > q.sdf;
        const sScale = reflection * interfaceGain * SPECULAR_GAIN * (bothSides ? 0.5 : 1);
        const kh = rxK * wallRoughnessCm(q.tissue, q.structure);
        const effDr = lk && q.tissue === Tissue.Valve ? drSpecValve : dr;
        const sp0 = sScale * wallInterfaceEcho(absSdf, nd, effDr, kh);
        if (sc > 0) {
          const spP = sScale * wallInterfaceEcho(absSdf, ndP, effDr, kh);
          const spM = sScale * wallInterfaceEcho(absSdf, ndM, effDr, kh);
          specular = 0.5 * sp0 + 0.25 * spP + 0.25 * spM;
        } else {
          specular = sp0;
        }
      }
      // A valve hit substitutes for the full elevation sum. On a side
      // plane integrate only the local interval, since the sum follows.
      if (!line && inH) {
        const cord = q.tissue === Tissue.Chordae;
        const leaflet = q.tissue === Tissue.Valve && q.structure !== Structure.RaWall;
        const adjacent = q.tissue === Tissue.Blood && (q.thinCm ?? 0) > 0;
        const hepatic = q.tissue === Tissue.Liver && q.structure === Structure.HepaticVein;
        if (cord || leaflet || adjacent || hepatic) {
          const e = sliceHalfWidthCm(range);
          const lens = e * lensSigmaRatio;
          const nx = adjacent ? q.sheetNx! : q.nx, ny = adjacent ? q.sheetNy! : q.ny, nz = adjacent ? q.sheetNz! : q.nz;
          const ne = nx * nrmH.x + ny * nrmH.y + nz * nrmH.z;
          const nb = nx * dhx + ny * dhy + nz * dhz;
          const h = hepatic ? 0.03 : q.thinCm ?? 0;
          if (cord && h > 0) {
            const fill = cordOccupancy(q.sdf, h, ne, lens);
            const gain = cordAngularGain(nb, h, rxK);
            // Centre replaces the slice (RMS). The two side pressures are
            // averaged with blood, so use their intercepted length fraction.
            sigma *= (centralPlane ? Math.sqrt(fill) : fill) * gain;
            specular *= fill * gain;
          } else if (h > 0) {
            const mv = q.structure === Structure.MitralAnterior || q.structure === Structure.MitralPosterior;
            const gap = adjacent || mv ? q.sheetGap! : q.sdf;
            const local = !centralPlane || (adjacent && nElev > 1);
            const width = membraneSigma(ne, nb, dr, range * dTheta, local ? e / Math.sqrt(12) : lens);
            const fill = membraneOccupancy(gap + 0.5 * h, h, width);
            const strength = Math.min(1, h / CUSP_REFERENCE_CM);
            if (adjacent) {
              // Partial volume beyond the last occupied tap. Retain the blood
              // label and its motion, and never extend calcium into the lumen.
              const envelope = 1 - smoothstep(0, SHEET_MARGIN_CM, gap);
              const scatter = TISSUE_PROPS[Tissue.Valve]!.reflect * LEAFLET_DIFFUSE_FLOOR * envelope * strength;
              sigma = Math.sqrt(sigma * sigma + fill * scatter * scatter);
            } else {
              const gain = q.structure === Structure.AorticValve ? strength : 1;
              sigma *= gain * Math.sqrt(fill);
              specular *= gain * fill * membraneFaceGain(h * nb, rxK);
            }
          }
        }
      }
      a.sigma = sigma;
      a.spec = specular;
    };
    let tail0 = 0,
      tail1 = 0,
      tail2 = 0;
    let lineTailSpec = 0,
      lineTailCalc = 0;
    let hitCenterAml = false;
    let sawLvCavity = false;
    const td1 = Math.exp(-dr / SPEC_TAIL_DECAY_CM),
      td2 = td1 * td1,
      td3 = td2 * td1;
    // Steady-state calcium tail weighting matching 2D's 3-sample FIR over drFrame when M-mode samples finer
    const tdF = lk ? Math.exp(-lk.frameDr / SPEC_TAIL_DECAY_CM) : td1;
    const lineCalcTailScale = lk
      ? tdF * (1 + tdF + tdF * tdF) * ((1 - td1) / Math.max(1e-6, td1))
      : 1;
    for (let si = 0; si < samples; si++) {
      const r = (si + 0.5) * dr;
      const idx = base + si;
      if (dead) {
        // M-mode lung zone: calibrated pleural incidence coherence, finite-aperture margin share, & chest-wall clutter loss
        const softR = lineDrop * Math.exp(-ATTEN_NP_PER_DB * SOFT_TISSUE_ATTEN_DB * fAtten * r);
        const clutLoss = clutterLoss(lungEntryT, softR, clutterWall);
        const depthShare =
          lungEntryShare < 1
            ? lungEntryShare + (1 - lungEntryShare) * smoothstep(0, lungRampSpan, r - lungEntryR)
            : 1;
        lungEcho(
          ctx,
          li,
          idx,
          r,
          lungEntryR,
          lungEntryT * depthShare * lungRevGain,
          lungCoherence * lungEntryEchoM,
          looks,
          re,
          im,
          clutLoss,
          lungClutterDecay(r, lungEntryR, steer),
          null,
          steer,
        );
        st[idx] = Structure.Lung;
        tr[idx] = 0;
        ti[idx] = Tissue.Lung;
        if (sg) sg[idx] = 0;
        continue;
      }
      const px = ox + dx * r,
        py = oy + dy * r,
        pz = oz + dz * r;
      const kind = classifyAt(px, py, pz, s);
      if (kind === 0) {
        lastLvWall = -1;
        for (let k = 0; k < looks; k++) {
          re[k * nFrame + idx] = 0;
          im[k * nFrame + idx] = 0;
        }
        st[idx] = Structure.None;
        tr[idx] = transmission;
        ti[idx] = Tissue.None;
        if (sg) sg[idx] = 0;
        tail2 = tail1;
        tail1 = tail0;
        tail0 = 0;
        lineTailSpec = 0;
        lineTailCalc = 0;
        continue;
      }
      const inHeart = kind === 2;
      const tissue = s.tissue;
      const props = TISSUE_PROPS[tissue]!;
      if (line && inHeart) {
        if (s.structure === Structure.MitralAnterior) hitCenterAml = true;
        else if (s.structure === Structure.LvCavity) sawLvCavity = true;
      }
      st[idx] = s.structure;
      tr[idx] = transmission;
      ti[idx] = tissue;
      if (heartFlag && inHeart) {
        heartFlag[idx] = 1;
      }
      // the LV segment of the tissue the beam crosses here (decision 152), from the same sample as the structure
      if (sg) sg[idx] = s.segment;
      if (tissue === Tissue.Lung) {
        // Synthetic soft-tissue seams soften the pleural line and its coherent A-line multiples while preserving diffuse reverberation.
        let entryEcho = 1;
        if (s.structure === Structure.Lung) {
          const { heart, thorax } = ctx.scene;
          const h = torsoToHeart(heart.frame, { x: px, y: py, z: pz });
          const recess = leftPosteriorPleuralRecess(h.x, h.y, h.z, heart.lv.lengthCm);
          entryEcho = lungBoundaryEchoWeight(thorax, px, py, pz, recess);
        }
        lungEntryEchoM = entryEcho;
        lungEntryR = r;
        // a frame's lung echoes are scaled by the beam's transmission at the entry in the beam march; a line's by its own
        lungEntryT = line ? transmission : 1;
        if (!line) {
          // a frame line: its pleura and reverberations are drawn once every line's entry is known, since how square the
          // pleura stands to the beam comes from the neighbouring lines' entries (decision 221)
          this.lungEntry[li] = si;
          this.lungEntryEcho[li] = entryEcho;
          for (let sj = si; sj < samples; sj++) {
            const j = base + sj;
            for (let k = 0; k < looks; k++) {
              re[k * nFrame + j] = 0;
              im[k * nFrame + j] = 0;
            }
            if (sj === si) continue;
            st[j] = Structure.Lung;
            tr[j] = 0;
            ti[j] = Tissue.Lung;
            if (sg) sg[j] = 0;
          }
          break;
        }
        // M-mode lung entry: probe neighbouring rays once to match 2D pleural slope coherence & finite-aperture penumbra
        let entryShare = 1;
        let pleuraLatGain = lk ? lk.lateralCoherent[si]! : 1;
        if (lk) {
          const drF = lk.frameDr;
          const wMax = Math.floor(PLEURA_SLOPE_WINDOW_CM / drF + 0.5);
          const isLungAt = (th: number, rr: number): number => {
            const c = Math.cos(th),
              snQ = Math.sin(th);
            const qx = ox + (beam.forward.x * c + beam.lateral.x * snQ) * rr;
            const qy = oy + (beam.forward.y * c + beam.lateral.y * snQ) * rr;
            const qz = oz + (beam.forward.z * c + beam.lateral.z * snQ) * rr;
            const kk = classifyAt(qx, qy, qz, s2);
            if (kk === 0) return -1;
            return s2.tissue === Tissue.Lung ? 1 : 0;
          };
          const probeEntry = (th: number): number => {
            if (isLungAt(th, r) === 1) {
              let lastLung = r;
              for (let step = 1; step <= wMax; step++) {
                const rr = r - step * drF;
                if (rr <= 0 || isLungAt(th, rr) !== 1) break;
                lastLung = rr;
              }
              return lastLung;
            }
            for (let step = 1; step <= wMax; step++) {
              const rr = r + step * drF;
              if (rr >= spec.depthCm) break;
              if (isLungAt(th, rr) === 1) return rr;
            }
            return r + wMax * drF;
          };
          let dEntry = 0,
            span = 1;
          if (li > 0 && li < spec.lines - 1) {
            dEntry = probeEntry(theta + dTheta) - probeEntry(theta - dTheta);
            span = 2;
          } else if (li > 0) {
            dEntry = r - probeEntry(theta - dTheta);
          } else if (li < spec.lines - 1) {
            dEntry = probeEntry(theta + dTheta) - r;
          }
          const incCos = pleuralIncidenceCos(dEntry, span * r * dTheta);
          lungCoherence = pleuralCoherence(incCos);
          // Finite-aperture lung-curtain penumbra matching 2D beamMarch at entry
          const K = beamWindowHalfLines(r, focus, dTheta, ctx.spatialCompound);
          const rPrev = Math.max(0.5 * drF, r - drF);
          let nBodyPrev = 0,
            nLungPrev = 0,
            nBodyNow = 0,
            nLungNow = 0;
          for (let j = -K; j <= K; j++) {
            const q = li + j;
            if (q < 0 || q >= spec.lines) continue;
            const thQ = theta + j * dTheta;
            const pFlag = isLungAt(thQ, rPrev);
            if (pFlag >= 0) {
              nBodyPrev++;
              if (pFlag === 1) nLungPrev++;
            }
            const nFlag = isLungAt(thQ, r);
            if (nFlag >= 0) {
              nBodyNow++;
              if (nFlag === 1) nLungNow++;
            }
          }
          const openFrac = nBodyPrev > 0 ? Math.max(0.15, (nBodyPrev - nLungPrev) / nBodyPrev) : 1;
          entryShare = nBodyNow > 0 ? nLungNow / nBodyNow : 1;
          lungEntryShare = entryShare;
          lungRampSpan = Math.min(0.16, Math.max(0.06, K * (Math.abs(dEntry) / span)));
          lungEntryT = Math.max(TRANSMISSION_FLOOR, transmission * openFrac);
          pleuraLatGain = 1 + (lk.lateralCoherent[si]! - 1) * incCos * incCos;
        }
        if (clutterWall > 0 && !seenFluid) {
          const softRefM = Math.max(TRANSMISSION_FLOOR, softTransmission * clutterWall);
          lungPlGain = pleuralBloodEnhanceGain(lungEntryT, softRefM, dhz, r, focus);
          lungRevGain = Math.sqrt(periBloodEnhanceGain(lungEntryT, softRefM, dhz));
        } else if (seenFluid) {
          const softRefM = Math.max(
            TRANSMISSION_FLOOR,
            clutterWall > 0 ? softTransmission * clutterWall : softTransmission,
          );
          lungPlGain = effusionEnhanceCap(lungEntryT, softRefM);
          lungRevGain = Math.sqrt(lungPlGain);
        } else {
          lungPlGain = 1;
          lungRevGain = 1;
        }
        pleuraEcho(
          ctx,
          li,
          idx,
          r,
          lungEntryT,
          lungCoherence,
          looks,
          re,
          im,
          steer * entryEcho * entryShare * lungPlGain,
          pleuraLatGain,
        );
        dead = true;
        continue;
      }
      acoustic(s, inHeart, true, r, acA);
      let sigma = acA.sigma;
      let specular = acA.spec;
      if (tissue === Tissue.Valve && (line || !s.thinCm || s.structure === Structure.RaWall)) {
        // a leaflet is a membrane thinner than the slice: it reads by the fraction of the slice it fills, full where it
        // stands across the plane and MEMBRANE_CM over the slice thickness where it lies in it; the side planes of the
        // high tier would miss it, so it takes no elevation average (decision 147)
        const nn = inHeart
          ? s.nx * nrmH.x + s.ny * nrmH.y + s.nz * nrmH.z
          : s.nx * nX + s.ny * nY + s.nz * nZ;
        const halfWidth = sliceHalfWidthCm(r);
        const w = s.membraneCm
          ? coaptationWeight(s.membraneCm, 2 * halfWidth, nn, s.nx * dhx + s.ny * dhy + s.nz * dhz,
            spec.depthCm / spec.samples, r * dTheta)
          : membraneWeight(nn, halfWidth);
        // This central sample replaces the elevation sum. Diffuse amplitude in the basal
        // tissue, including its mineral scatterers, follows the square root of occupied volume.
        const mitral =
          s.structure === Structure.MitralAnterior || s.structure === Structure.MitralPosterior;
        const diffuseFill = mitral ? w + mitralInsertionShare(s.mz) * (Math.sqrt(w) - w) : w;
        sigma *= diffuseFill;
        specular *= w;
      } else if (tissue === Tissue.Chordae && (line || !s.thinCm)) {
        // a cord thinner than the slice reads by the fraction of the slice it fills, and takes no elevation average
        // either (decision 227); center elevation plane scales incoherent scatter by sqrt(w)
        const w = cordWeight(s.nx * nrmH.x + s.ny * nrmH.y + s.nz * nrmH.z, sliceHalfWidthCm(r));
        sigma *= Math.sqrt(w);
        specular *= w;
      }
      // Finite 2.5 MHz lateral beamwidth capture on M-mode rays for the compact point-like lateral
      // tricuspid annulus (TAPSE): a real diverging far-field beam (±0.34 cm at 11-13.5 cm) keeps the
      // lateral TV hinge continuously inside the beam across ED<->ES instead of dropping to black.
      // Extended oblique mitral leaflets are NOT widened here (keeping PLAX C-D, E/A, and AR flutter
      // razor-sharp); missed open-diastole AML (e.g. HOCM at theta=0.10) is recovered post-march only
      // when the central ray hits zero AML samples.
      let latCaptured = false;
      let latMx = 0,
        latMy = 0,
        latMz = 0;
      if (line && inHeart && tissue === Tissue.Blood) {
        let bestS = 0,
          bestP = 0;
        for (let oi = 0; oi < MMODE_ANN_LAT_OFFSETS.length; oi++) {
          const off = MMODE_ANN_LAT_OFFSETS[oi]!;
          const kk = classifyAt(px + pxT * off, py + pyT * off, pz + pzT * off, s2);
          if (kk !== 2 || s2.structure !== Structure.TricuspidAnnulus) continue;
          const wLat = Math.exp((-0.5 * off * off) / (0.30 * 0.30)) * 1.35;
          acoustic(s2, true, true, r, acB);
          const ls = acB.sigma * wLat;
          const lp = acB.spec * wLat;
          if (ls + lp > bestS + bestP) {
            bestS = ls;
            bestP = lp;
            latCaptured = true;
            latMx = s2.mx;
            latMy = s2.my;
            latMz = s2.mz;
          }
        }
        if (latCaptured) {
          if (bestS > sigma) sigma = bestS;
          if (bestP > specular) specular = bestP;
        }
      }
      const specCentral = specular;
      let mineralFill = s.mineralFraction;
      const membrane = tissue === Tissue.Valve || tissue === Tissue.Chordae;
      if (nElev > 1 && (!membrane || calcified)) {
        // slice thickness: the beam's elevational width grows away from the focus; backscatter and interface
        // echo are the weighted mean over the slice (¼ ½ ¼ fundamental; THI ramps 0.10/0.80/0.10 near → 0.15/0.70/0.15 far)
        const e = sliceHalfWidthCm(r);
        const wSide = elevSideWeightAt(harm ? 1 : 0, r);
        const wCenter = 1 - 2 * wSide;
        // The central membrane replaces only the echo. Integrate mineral over the actual slice.
        mineralFill *= wCenter;
        let accS = sigma * wCenter,
          accP = specular * wCenter,
          wsum = wCenter;
        for (let k = -1; k <= 1; k += 2) {
          const kk = classifyAt(px + nX * k * e, py + nY * k * e, pz + nZ * k * e, s2);
          if (kk > 0 && s2.tissue !== Tissue.Lung) {
            mineralFill += wSide * s2.mineralFraction;
            if (membrane) continue;
            const inH2 = kk === 2;
            acoustic(s2, inH2, false, r, acB);
            // Match GLSL_PASS_A_ECHO on elevation side planes (uElevK != 0): apply membrane/cord slice occupancy
            // without centralMitral so side-plane leaflets and chordae match WebGL2 1:1.
            if (s2.tissue === Tissue.Valve && (!s2.thinCm || s2.structure === Structure.RaWall)) {
              const nn = inH2
                ? s2.nx * nrmH.x + s2.ny * nrmH.y + s2.nz * nrmH.z
                : s2.nx * nX + s2.ny * nY + s2.nz * nZ;
              const wm =
                s2.membraneCm && s2.membraneCm > 0
                  ? coaptationWeight(
                      s2.membraneCm,
                      2 * e,
                      nn,
                      s2.nx * dhx + s2.ny * dhy + s2.nz * dhz,
                      dr,
                      r * dTheta,
                    )
                  : membraneWeight(nn, e);
              acB.sigma *= wm;
              acB.spec *= wm;
            } else if (s2.tissue === Tissue.Chordae && !s2.thinCm) {
              const nn = inH2
                ? s2.nx * nrmH.x + s2.ny * nrmH.y + s2.nz * nrmH.z
                : s2.nx * nX + s2.ny * nY + s2.nz * nZ;
              const wc = cordWeight(nn, e);
              acB.sigma *= wc;
              acB.spec *= wc;
            }
            const isAoSide =
              inH2 &&
              endOn > 0 &&
              (s.structure === Structure.AorticRoot ||
                s.structure === Structure.Lvot ||
                s.structure === Structure.LaAppendage) &&
              s2.tissue === Tissue.VesselWall &&
              s2.structure === Structure.AorticRoot;
            const isLaSide =
              inH2 &&
              (s.structure === Structure.LaCavity || s.structure === Structure.LaAppendage) &&
              s2.tissue === Tissue.Myocardium &&
              s2.structure === Structure.LaWall;
            const isRaSide =
              inH2 &&
              s.structure === Structure.RaCavity &&
              s2.tissue === Tissue.Myocardium &&
              s2.structure === Structure.RaWall;
            const isAscAoSide =
              inH2 &&
              s.structure === Structure.AscendingAorta &&
              s2.tissue === Tissue.VesselWall &&
              s2.structure === Structure.AscendingAorta;
            if (tissue === Tissue.Blood && (isAoSide || isLaSide || isRaSide || isAscAoSide)) {
              const outOfPlane = Math.abs(s2.nx * nrmH.x + s2.ny * nrmH.y + s2.nz * nrmH.z);
              let detached: number;
              if (isAoSide) {
                const axial = dr * (s2.nx * dhx + s2.ny * dhy + s2.nz * dhz);
                const lateral = Math.max(r * dTheta, beamHalfWidthCm(r, focus)) * (s2.nx * pxH + s2.ny * pyH + s2.nz * pzH);
                const cell = Math.max(0.0001, Math.hypot(axial, lateral));
                detached = endOn * smoothstep(cell, 2 * cell, e * outOfPlane);
              } else {
                detached = smoothstep(0.5, 0.68, outOfPlane);
              }
              acB.sigma += detached * (sigma - acB.sigma);
              acB.spec += detached * (specular - acB.spec);
            }
            accS += wSide * acB.sigma;
            accP += wSide * acB.spec;
            wsum += wSide;
          }
        }
        if (!membrane) {
          sigma = accS / wsum;
          specular = accP / wsum;
        }
      }
      if (mineral) mineral[idx] = mineralFill;
      // Spontaneous echo contrast ("smoke" / SEC) in low-flow stasis chambers (exact mirror of GLSL_PASS_B_MAIN)
      if (tissue === Tissue.Blood && (ctx.secLa > 0 || ctx.secLv > 0)) {
        const hf = heart.frame;
        const dpx = px - hf.origin.x;
        const dpy = py - hf.origin.y;
        const dpz = pz - hf.origin.z;
        const hx = dpx * hf.ex.x + dpy * hf.ex.y + dpz * hf.ex.z;
        const hy = dpx * hf.ey.x + dpy * hf.ey.y + dpz * hf.ey.z;
        const hz = dpx * hf.ez.x + dpy * hf.ez.y + dpz * hf.ez.z;
        let sec = 0;
        if (s.structure === Structure.LaCavity) {
          sec = ctx.secLa;
        } else if (s.structure === Structure.LaAppendage) {
          sec = Math.min(1, ctx.secLa * SEC_LAA_BOOST);
        } else if (s.structure === Structure.LvCavity && ctx.secLv > 0) {
          const lvApex = (hz - ctx.scene.heartPose.zAnn) / Math.max(1, ctx.scene.heartPose.lengthNow);
          const lvFrac = 0.2 + 0.8 * Math.max(0, Math.min(1, lvApex / 0.75));
          sec = ctx.secLv * lvFrac;
        }
        if (sec > 0) {
          // fresh blood the mitral inflow brings has not aggregated: cleared about the orifice (atrium) or the inflow axis
          const mv = ctx.scene.heartPose.valves.mitral;
          const dmx = hx - ctx.scene.heartPose.swingX - mv.cx;
          const dmy = hy - mv.cy;
          const dmz = s.structure === Structure.LvCavity ? 0 : hz - ctx.scene.heartPose.zAnn;
          const keep = secOrificeKeep(ctx.secShear, dmx * dmx + dmy * dmy + dmz * dmz);
          const sx = hx * SEC_FREQ + ctx.secShift * SEC_DRIFT_X;
          const sy = hy * SEC_FREQ - ctx.secShift * SEC_DRIFT_Y;
          const sz = hz * SEC_FREQ;
          const swirl =
            0.5 +
            0.5 *
              Math.sin(sx + 0.85 * Math.cos(sy * 1.15 + sz * 0.75)) *
              Math.cos(sy * 0.9 - 0.75 * Math.sin(sz * 1.1 - sx * 0.65));
          sigma += sec * keep * SEC_GAIN * (SEC_BASE_FLOOR + (1 - SEC_BASE_FLOOR) * swirl * swirl);
        }
      }
      // the beam's on-axis sensitivity at this depth: wide near the face, narrowest at the focus (decision 144), and the
      // elements' directivity as the line is steered
      const vSnap =
        !line && tissue === Tissue.Valve ? valveSnapFor(s.structure, ctx.scene.heartPose.state) : 0;
      if (vSnap > 0) {
        specular *= 1 - VALVE_SNAP_SPEC_DROP * vSnap;
        sigma *= 1 + VALVE_SNAP_DIFFUSE_BOOST * vSnap;
      }
      // Myocardial Cyclic Variation of Integrated Backscatter (CVIB): mirrors GLSL_PASS_B_MAIN
      // Atrial walls & PV myocardial sleeves (LaWall/RaWall/IAS/PV) fill during ventricular systole and are excluded.
      if (
        tissue === Tissue.Myocardium &&
        s.structure !== Structure.LaWall &&
        s.structure !== Structure.RaWall &&
        s.structure !== Structure.InteratrialSeptum &&
        s.structure !== Structure.PulmonaryVein
      ) {
        const segId = s.segment;
        const segMotion =
          segId >= 1 && segId <= 17 && heart.regionalMeanFrac > 0
            ? Math.min(1, heart.segAmp[segId] ?? 1)
            : 1;
        const isLvWall = s.structure >= Structure.LvWallSeptal && s.structure <= Structure.LvApex;
        sigma *= myoCvibGain(ctx.scene.heartPose.state.contraction, segMotion * (isLvWall ? myoCvibAniso(dhz) : 1));
        if (isLvWall) sigma *= lvApicalSheetGain(dhz);
      }
      const focusGain = focusingGain(r, focus);
      // Same central interface as the axial tail, before elevation blending in both engines.
      if (!line && clutter > 0 && specCentral > 0)
        ctx.wallSource[idx] = chestWallSource(s.structure, specCentral) * focusGain;
      const fg = focusGain * steer;
      sigma *= fg;
      specular *= fg;
      // coaptationWeight already integrates the leaflet over both in-plane pitches and elevation.
      // Calibrate only the direct echo of membranes unresolved within the imaging plane.
      const cellIntegrated = tissue === Tissue.Valve && (s.membraneCm ?? 0) > 0;
      if (framePsf && membrane && !cellIntegrated) specular *= framePsf.coherentPeakScale ?? 1;
      let tailCoh = 0;
      if (!line) {
        const tail = tail0 * td1 + tail1 * td2 + tail2 * td3;
        if (tail > 0) {
          const tScaled = tail * fg;
          sigma += 0.65 * tScaled;
          specular += 0.35 * tScaled;
        }
        const extraQ = Math.round(Math.max(0, Math.min(1, s.extraReflect)) * 255) / 255;
        tail2 = tail1;
        tail1 = tail0;
        tail0 = interfaceTailSource(specCentral, extraQ) + valveSnapTrail(tissue, vSnap, specCentral);
      } else {
        lineTailSpec *= td1;
        lineTailCalc *= td1;
        const tail = lineTailSpec + lineTailCalc;
        if (tail > 0) {
          const tScaled = tail * fg;
          sigma += 0.65 * tScaled;
          tailCoh = 0.35 * tScaled;
        }
        const extraQ = Math.round(Math.max(0, Math.min(1, s.extraReflect)) * 255) / 255;
        const spTail =
          Math.max(0, specCentral - SPEC_TAIL_THRESHOLD) *
          SPEC_TAIL_GAIN *
          (lk ? Math.min(1, dr / lk.frameDr) : 1);
        const caTail = Math.min(
          CALC_TAIL_GAIN,
          Math.max(0, (extraQ - CALCIUM_ATTEN_THRESHOLD) / (1 - CALCIUM_ATTEN_THRESHOLD)) *
            CALC_TAIL_GAIN,
        );
        lineTailSpec += spTail;
        lineTailCalc += caTail * lineCalcTailScale * 0.42;
      }
      // Per-depth grid-density speckle normalization in 2D frames (exact mirror of GLSL_PASS_B_MAIN uPsf .b)
      if (framePsf) sigma *= framePsf.speckleScale[si]!;
      // complex scatterer phasor of the central plane, anchored in tissue coordinates (moves with the tissue). Across the
      // plane its lattice cell is the slice thickness, as for an M-mode line (decision 99): at the scatterer cell (0.4 mm)
      // a probe tilt that moved the plane by 0.31 mm at 9 cm left the myocardial speckle with a correlation of 0.71, for a
      // slice about 4 mm thick there
      const nhx = inHeart ? nrmH.x : nX,
        nhy = inHeart ? nrmH.y : nY,
        nhz = inHeart ? nrmH.z : nZ;
      const wall = inHeart && tissue === Tissue.Myocardium && s.myo && s.myo.u >= 0 ? s.myo : undefined;
      const mxSc = wall ? wall.m[0] : s.mx, mySc = wall ? wall.m[1] : s.my, mzSc = wall ? wall.m[2] : s.mz;
      // A depth-dependent rescaling of the absolute material point slides the
      // carrier during contraction. Use a single effective slice pitch.
      // The physical PSF and side-plane integration still use instantaneous r.
      const scatterElevFreq = 1 / (2 * (wall ? MYO_CARRIER_HALF_CM : sliceHalfWidthCm(r))
        * (ctx.scene.physics.scatterElevationScale ?? 1));
      const across = (SCATTER_FREQ - scatterElevFreq) * (mxSc * nhx + mySc * nhy + mzSc * nhz);
      const qx = mxSc * SCATTER_FREQ - across * nhx + (tissue === Tissue.Blood ? ctx.bloodShift : 0),
        qy = mySc * SCATTER_FREQ - across * nhy,
        qz = mzSc * SCATTER_FREQ - across * nhz;
      // bright grains of the parenchyma: a sparse coherent component over the diffuse scatterers, the same in every look
      // (decision 145). The grain lattice is anchored in tissue coordinates at the tissue's grain frequency; across the
      // plane its cell is the slice thickness where that is coarser, as for the scatterer phasor, and the slice
      // integrates the grains it holds across (`grainCoef`). An M-mode line places its grains per structure run after
      // the march (`renderMmodeLine`), like its scatterers
      let grain = 0;
      const gf = props.grain;
      const grainTissue = tissue === Tissue.Myocardium || tissue === Tissue.Muscle;
      const latCoh = lk ? lk.lateralCoherent[si]! : 1;
      if (line && inHeart && clutterWall < 0)
        clutterWall = Math.min(1, transmission / softTransmission);
      const isLvMyoM =
        tissue === Tissue.Myocardium &&
        s.structure >= Structure.LvWallSeptal &&
        s.structure <= Structure.LvApex;
      const isLaWallM = s.structure === Structure.LaWall;
      const isPeriTargetM =
        tissue === Tissue.Pericardium ||
        s.structure === Structure.PericardialFat ||
        s.structure === Structure.PosteriorMediastinum ||
        s.structure === Structure.DescendingAorta;
      let trLineEcho = transmission;
      if (line && isLvMyoM) {
        trLineEcho =
          transmission *
          lvBloodEnhanceGain(
            transmission,
            Math.max(
              TRANSMISSION_FLOOR,
              clutterWall > 0 ? softTransmission * clutterWall : softTransmission,
            ),
            dhz,
          );
      } else if (line && clutterWall > 0 && !seenFluid && isLaWallM) {
        trLineEcho =
          transmission *
          lvBloodEnhanceGain(
            transmission,
            Math.max(TRANSMISSION_FLOOR, softTransmission * clutterWall),
            dhz,
          );
      } else if (line && clutterWall > 0 && !seenFluid && isPeriTargetM) {
        trLineEcho =
          transmission *
          periBloodEnhanceGain(
            transmission,
            Math.max(TRANSMISSION_FLOOR, softTransmission * clutterWall),
            dhz,
          );
      }
      if (line && seenFluid && tissue !== Tissue.Fluid && tissue !== Tissue.Blood) {
        const softRefM = Math.max(
          TRANSMISSION_FLOOR,
          clutterWall > 0 ? softTransmission * clutterWall : softTransmission,
        );
        trLineEcho = Math.min(
          trLineEcho,
          Math.max(trLineEcho, transmission) * effusionEnhanceCap(transmission, softRefM),
        );
      }
      if (line && harm) trLineEcho *= harmonicEchoGain(transmission / lineDrop, r, focus, ctx.scene.physics.frequencyMHz);
      // point scatterers draw parenchyma's bright grains with their strong scatterers (decision 356);
      // liver relies on double-scale parenchymal heterogeneity instead of coherent polka-dot spikes
      if (grainTissue && !field) {
        const isLvMyoG = isLvMyoM;
        const gScale = isLvMyoG ? lvMyoGrainScale(myoIb) : 1;
        if (line && lk) {
          line.grainScale[si] =
            sigma * GRAIN_GAIN * gScale * acA.bundle * trLineEcho * lk.smooth * latCoh * lk.speckleScaleAt[si]!;
          line.grainCells[si] = gf;
        } else {
          let gx = mxSc, gy = mySc, gz = mzSc;
          if (isLvMyoG && !wall) {
            const mn = s.mx * s.nx + s.my * s.ny + s.mz * s.nz;
            const dn = (MYO_SHEET_NORM_SCALE - MYO_SHEET_TANG_SCALE) * mn;
            gx = MYO_SHEET_TANG_SCALE * s.mx + dn * s.nx;
            gy = MYO_SHEET_TANG_SCALE * s.my + dn * s.ny;
            gz = MYO_SHEET_TANG_SCALE * s.mz + dn * s.nz;
          }
          const ga = gf - Math.min(gf, scatterElevFreq);
          const gm = (gx * nhx + gy * nhy + gz * nhz) * ga;
          grain =
            sigma *
            GRAIN_GAIN *
            gScale * acA.bundle *
            grainCoef(
              gx * gf - gm * nhx + GR_X,
              gy * gf - gm * nhy + GR_Y,
              gz * gf - gm * nhz + GR_Z,
              latA,
              latB,
              latC,
            );
        }
      }
      // a frame forms one complex signal per compounding look: the scatterer and clutter phasors differ between looks,
      // the coherent echoes (specular, ring-down) do not (decision 145); an M-mode line keeps one look
      let sRe = 0,
        sIm = 0;
      if (line && lk) {
        // M-mode line (decision 84): the lattice axes follow the beam, with the beam width as the cell across it; the
        // coordinate along the beam is set per structure after the march (`renderMmodeLine`), so only σ is kept here
        const a = inHeart ? line.heartAxes : line.torsoAxes;
        if (wall) {
          this.mmode.setWallMaterial(si, wall.m);
        } else if (latCaptured) {
          line.along[si] = latMx * a[0]! + latMy * a[1]! + latMz * a[2]!;
          line.across[si] = (latMx * a[3]! + latMy * a[4]! + latMz * a[5]!) * lk.lateralCells[si]!;
          line.elevation[si] = (latMx * a[6]! + latMy * a[7]! + latMz * a[8]!) * lk.elevationCells[si]!;
        } else {
          line.along[si] = inHeart ? NaN : s.mx * a[0]! + s.my * a[1]! + s.mz * a[2]!;
          line.across[si] = (s.mx * a[3]! + s.my * a[4]! + s.mz * a[5]!) * lk.lateralCells[si]!;
          line.elevation[si] =
            (s.mx * a[6]! + s.my * a[7]! + s.mz * a[8]!) * lk.elevationCells[si]! +
            (tissue === Tissue.Blood ? line.bloodCells : 0);
        }
        line.sigma[si] = sigma * lk.incoherentAt[si]! * trLineEcho;
        const specScale = tissue === Tissue.Valve ? specValveScale : lk.specular;
        sRe = (specular * specScale + tailCoh * lk.smooth) * latCoh;
        sIm = 0;
      }
      let cm = 0, wallReturn = 0;
      if (clutter > 0) {
        cm = chestWallClutter(ctx, li, r);
        mix.fixed = 1;
        mix.re = 1;
        mix.im = 0;
        if (s.structure >= Structure.LvWallSeptal && s.structure <= Structure.LvApex) {
          lastLvWall = si;
          const restRange = s.mx * dhx + s.my * dhy + (s.mz + materialZOrigin) * dhz;
          wallPhase = (emitterRange + r - restRange) * wallPhasePerCm;
        } else if (s.structure !== Structure.LvCavity) {
          lastLvWall = -1;
        } else if (lastLvWall >= 0 && cm > 0) {
          const diffuse =
            chestWallDiffuseHaze(r, ctx.scene.thorax.chestWall, harm ? 1 : 0) *
            windowClutterAt(ctx, li) *
            clutter;
          const fraction = Math.exp(-(si - lastLvWall) * dr / LV_WALL_CLUTTER_DECAY_CM) * diffuse / cm;
          lvWallClutterMix(wallPhase, fraction, mix);
        }
        // The reverberation of the chest wall lives in the wall: it pays the wall's own loss, at most the soft-tissue loss of
        // its depth (decision 263: it is not reinforced behind fluid or blood). Past the heart's surface it is an echo of
        // the wall that arrives late, not sound that crossed the heart, so it carries on with the soft-tissue loss from
        // what it had there (decision 312). It used to take the loss of whatever the line crossed, so the right ventricle
        // of the four-chamber view, reached through the apex and the septum, lost its haze: the band beside the septum
        // read 40 grey against 48-74 in CAMUS Good. A frame's line leaves it unscaled for the beam march, which applies
        // that loss with the beam's transmission (`clutterLoss`); an M-mode line applies it here with its own.
        if (line) {
          cm *= clutterLoss(transmission, softTransmission, clutterWall) / transmission;
        } else {
          cm *= chestWallPathSurvival(r, harm ? 1 : 0);
          wallReturn = chestWallReverbAt(ctx, li, si, r) * steer;
        }
      }
      const cx = ox * CLUTTER_FREQ + li * CLUTTER_LINE_FREQ,
        cy = oy * CLUTTER_FREQ + oz * CLUTTER_FREQ,
        cz = r * SCATTER_FREQ;
      const ringDown = r < RINGDOWN_CM ? transducerRingdown(r) * ringdownScale : 0; // concentric near-field transducer ring-down
      if (line && lk) {
        // an M-mode line scales its echoes by its own transmission (no lateral neighbours), with clutter untouched
        let outRe = sRe * trLineEcho + ringDown * lk.smooth * latCoh * transmission;
        let outIm = sIm * trLineEcho;
        if (cm > 0) {
          const isBlood = tissue === Tissue.Blood;
          const nf = 1 - smoothstep(7, 9, r);
          if (isBlood && lastLvWall < 0 && mPulse !== 0 && nf > 0) {
            lvWallClutterMix(mPulse * 0.55 + r * 2.1, 0.72 * nf, mix);
          }
          const cxDrift = mPulse * nf * (isBlood ? 0.34 : 0.18);
          const cyDrift = mPulse * nf * (isBlood ? 0.23 : 0.12);
          sampleClutter(cx, cy, cz, cxDrift, cyDrift, 0);
          outRe += cm * clutterRe * incAxial * transmission;
          outIm += cm * clutterIm * incAxial * transmission;
        }
        re[idx] = outRe;
        im[idx] = outIm;
      } else {
        // Ring-down originates in the transducer and has no tissue buildup.
        if (harm) this.tmpIm[idx] = ringDown;
        // a frame's echoes are scaled by the beam's transmission in the beam march
        for (let k = 0; k < looks; k++) {
          const sx = LOOK_SHIFT[k]![0],
            sy = LOOK_SHIFT[k]![1],
            sz = LOOK_SHIFT[k]![2];
          let zr: number, zi: number;
          if (field) {
            // point scatterers of the sample's neighbourhood on the probe's axes in the material frame (decision 351);
            // flowing blood is a new realization in every frame, shifted along x as the lattice is (decision 163)
            const fa = inHeart ? fwdH : beam.forward,
              la = inHeart ? latH : beam.lateral,
              na = inHeart ? nrmH : beam.normal;
            const mx = mxSc + (tissue === Tissue.Blood ? ctx.bloodShift / SCATTER_FREQ : 0);
            field.phasor(
              mx * fa.x + mySc * fa.y + mzSc * fa.z,
              mx * la.x + mySc * la.y + mzSc * la.z,
              mx * na.x + mySc * na.y + mzSc * na.z,
              ct,
              sn,
              r,
              dr,
              r * dTheta,
              sliceHalfWidthCm(r) * ELEVATION_SIGMA_PER_HALF_WIDTH,
              kWave,
              seed,
              grainTissue ? STRONG_SCATTERER_FRACTION : 0,
              ph,
              acA.bundle,
            );
            zr = ph.re;
            zi = ph.im;
          } else {
            zr =
              (latticeNoise3(qx + sx, qy + sy, qz + sz, latA) +
                latticeNoise3(qx * R + PRB_X + sx, qy * R + PRB_Y + sy, qz * R + PRB_Z + sz, latB) -
                1) *
              PHASOR_NORM;
            zi =
              (latticeNoise3(qx + PIA_X + sx, qy + PIA_Y + sy, qz + PIA_Z + sz, latC) +
                latticeNoise3(qx * R + PIB_X + sx, qy * R + PIB_Y + sy, qz * R + PIB_Z + sz, latA) -
                1) *
              PHASOR_NORM;
          }
          if (wall) {
            speckleResidual(ctx.speckleClock, mxSc, mySc, mzSc, k, ph);
            zr = SPECKLE_CARRIER_GAIN * zr + SPECKLE_RESIDUAL_GAIN * ph.re;
            zi = SPECKLE_CARRIER_GAIN * zi + SPECKLE_RESIDUAL_GAIN * ph.im;
          }
          re[k * nFrame + idx] = sigma * zr + specular + grain + (harm ? 0 : ringDown);
          im[k * nFrame + idx] = sigma * zi;
          if (clutter > 0 && clutRe && clutIm) {
            if (cm > 0) sampleClutter(cx, cy, cz, sx, sy, sz);
            clutRe[k * nFrame + idx] = cm * clutterRe + wallReturn;
            clutIm[k * nFrame + idx] = cm * clutterIm;
          }
        }
      }
      // two-way amplitude loss integrated over the sample's length (decision 89): 0.23 Np per dB·cm⁻¹·MHz⁻¹ of one-way
      // attenuation, so a layer loses the same whatever the sampling. Bone, calcium and spine used a fixed 1.2 Np per
      // sample, which made a rib's shadow depend on the quality tier (17 dB between low and high behind 4 mm of rib).
      // A frame integrates the mineral separately in beamMarch. A single M-mode line pays it here.
      const wallExtraDb =
        !inHeart && (tissue === Tissue.Fat || tissue === Tissue.Muscle)
          ? CHEST_WALL_ATTEN_DB * ctx.windowAttenuation
          : 0;
      const attenNp = ATTEN_NP_PER_DB * (props.attenuation + wallExtraDb) * fAtten * dr
        + (line ? mineralAttenNp(mineralFill * dr, fAtten) : 0);
      if (atten) atten[idx] = attenNp;
      if (tissue === Tissue.Fluid) seenFluid = true;
      transmission *= Math.exp(-attenNp);
      if (transmission < TRANSMISSION_FLOOR) transmission = TRANSMISSION_FLOOR;
      softTransmission *= Math.exp(-ATTEN_NP_PER_DB * SOFT_TISSUE_ATTEN_DB * fAtten * dr);
      if (softTransmission < TRANSMISSION_FLOOR) softTransmission = TRANSMISSION_FLOOR;
    }
    // Post-march off-axis open-diastole AML recovery (M-mode only): fires STRICTLY when the central ray
    // crossed the LV cavity during mitral diastole (`mvOpen > 0.1`) yet missed `MitralAnterior` completely
    // (e.g. HOCM SAM cursor at theta=0.10 during late diastole). Directly intersected mitral leaflets in
    // Normal, MS, AR, HFrEF, and HOCM SAM/E-wave never enter this block, preserving 100% razor-sharp lines.
    if (line && lk && !hitCenterAml && sawLvCavity && ctx.scene.heartPose.valves.mitral.open > 0.1) {
      const a = line.heartAxes;
      for (let si = 0; si < samples; si++) {
        const idx = base + si;
        if (st[idx] !== Structure.LvCavity || ti[idx] !== Tissue.Blood) continue;
        const r = (si + 0.5) * dr;
        const px = ox + dx * r,
          py = oy + dy * r,
          pz = oz + dz * r;
        let bestS = 0,
          bestP = 0,
          hit = false;
        let mx = 0,
          my = 0,
          mz = 0;
        for (let oi = 0; oi < MMODE_AML_LAT_OFFSETS.length; oi++) {
          const off = MMODE_AML_LAT_OFFSETS[oi]!;
          const kk = classifyAt(px + pxT * off, py + pyT * off, pz + pzT * off, s2);
          if (kk !== 2 || s2.structure !== Structure.MitralAnterior) continue;
          const wLat = Math.exp((-0.5 * off * off) / (0.16 * 0.16));
          acoustic(s2, true, true, r, acB);
          const nn2 = s2.nx * nrmH.x + s2.ny * nrmH.y + s2.nz * nrmH.z;
          const hw2 = sliceHalfWidthCm(r);
          const wm2 = s2.membraneCm
            ? coaptationWeight(
                s2.membraneCm,
                2 * hw2,
                nn2,
                s2.nx * dhx + s2.ny * dhy + s2.nz * dhz,
                spec.depthCm / spec.samples,
                r * dTheta,
              )
            : membraneWeight(nn2, hw2);
          const ls = acB.sigma * (wm2 + mitralInsertionShare(s2.mz) * (Math.sqrt(wm2) - wm2)) * wLat;
          const lp = acB.spec * wm2 * wLat;
          if (ls + lp > bestS + bestP) {
            bestS = ls;
            bestP = lp;
            mx = s2.mx;
            my = s2.my;
            mz = s2.mz;
            hit = true;
          }
        }
        if (hit) {
          const fg = focusingGain(r, focus) * steer;
          const trHere = tr[idx]!;
          const sigNew = bestS * fg * lk.incoherentAt[si]! * trHere;
          if (sigNew > line.sigma[si]!) {
            line.sigma[si] = sigNew;
            line.along[si] = mx * a[0]! + my * a[1]! + mz * a[2]!;
            line.across[si] = (mx * a[3]! + my * a[4]! + mz * a[5]!) * lk.lateralCells[si]!;
            line.elevation[si] = (mx * a[6]! + my * a[7]! + mz * a[8]!) * lk.elevationCells[si]!;
          }
          const spAdd = bestP * fg * specValveScale * lk.lateralCoherent[si]! * trHere;
          if (spAdd > 0) re[idx] = re[idx]! + spAdd;
        }
      }
    }
  }
}
