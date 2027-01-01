import { CHORD_STRIDE } from '@/simulator/anatomy/chordae';
import { SHEET_MARGIN_CM } from '@/simulator/anatomy/mitralValve';
import type { BeamFrame } from '@/simulator/probe/pose';
import { allocPolarFrame, type ImageFormation, type PolarFrame, type PolarFrameSpec, type RendererBackend, type Scene } from '../types';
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
import { anchorsCached } from '@/simulator/anatomy/anchors';
import { IAS_FOSSA_DESCENT_SHARE } from '@/simulator/anatomy/laGeometry';
import { torsoToHeart } from '@/simulator/anatomy/heartFrame';
import { acousticCos, acousticSin } from '@/core/acousticTrig';
import { smoothstep } from '@/core/vec3';
import {
  classifyThorax,
  descAortaScale,
  isAnteriorLung,
  leftPosteriorPleuralRecess,
} from '@/simulator/anatomy/thoraxModel';
import { lungBoundaryEchoWeight, pleuralIncidenceAt, pleuralRayWeight, refinePleuralRange } from '../acoustic/pleuralBoundary';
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
  pathAttenuationDb,
  SOFT_TISSUE_ATTEN_DB,
  softTissueTransmission,
  BLOOD_HARMONIC_SIGMA,
  secFilaments,
  secVentricularGain,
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
  CALCIUM_FACET_FREQ,
  calciumFacetGain,
  harmonicMineralFill,
  CALCIUM_GAIN,
  CALCIUM_OFFSET,
  calciumNodule,
  CALC_TAIL_GAIN,
  CLUTTER_FREQ,
  LV_WALL_CLUTTER_DECAY_CM,
  chestWallDiffuseHaze,
  delayedWallSurvival,
  chestWallScreen,
  TX_APERTURE_SPREAD,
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
  LIVER_LOBULAR_FREQ,
  LIVER_LOBULAR_DB,
  LIVER_GRAIN_SCALE,
  PORTAL_CUFF_DIFFUSE,
  SEPTAL_DISARRAY_FREQ,
  SEPTAL_GLINT_PER_DB,
  septalDisarrayDb,
  LIVER_FINE_FREQ,
  LIVER_FINE_OFFSET,
  MYO_FINE_FREQ,
  MYO_FINE_OFFSET,
  MYO_MACRO_FREQ,
  MYO_MACRO_OFFSET,
  MYO_TRABEC_FREQ,
  MYO_TRABEC_OFFSET,
  MITRAL_ANNULUS_BLOOD_SPECULAR,
  mitralAnnulusBackscatter,
  mitralInsertionShare,
  softMitralAnnulusShare,
  FIBROUS_CENTRE_DB,
  RIGHT_WALL_DIFFUSE,
  RIGHT_WALL_OBLIQUE,
  atrialDiffuseGain,
  venousSleeveGain,
  endocardialFacetGain,
  fossaEchoGain,
  lvProjectionGain,
  lvLocalTransmission,
  pericardialProjectionGain,
  wallRoughnessCm,
  LEAFLET_DIFFUSE_FLOOR,
  PERI_DIFFUSE_FLOOR,
  PERI_LAMINAR_GAIN,
  DIAPHRAGM_LAMINAR_GAIN,
  laminarDiffuseGain,
  pericardiumRegionalGain,
  GREAT_VESSEL_DIFFUSE_SCALE,
  GREAT_VESSEL_GRAZING_FLOOR,
  arterialWallGain,
  GREAT_VESSEL_SPECULAR_SCALE,
  IVC_SPECULAR_SCALE,
  ARCH_BRANCH_DIFFUSE_SCALE,
  ARCH_BRANCH_SPECULAR_SCALE,
  SUP_MEDIAST_FASCIA_SCALE,
  CRURAL_DIFFUSE_DB,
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
  retroAtrialGain,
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
  pleuralCoherence,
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
  cordBeamPower,
  cordScatterPower,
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
import { drawLungFrame, MmodePleuralRays } from './lungEcho';
import { AmmPath } from './ammPath';
import { isThinTarget, mmodeBeam } from './mmodeBeam';
import { mmodeClutterClock, MmodeLineBuffers, synthesizeMmodeLine } from './mmodeScatter';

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

/** Project each candidate into the beam before summing incoherent powers.
 * Visit in ascending order, including bit 31, as in pass A. The beam
 * frame stays scalar to avoid per-sample allocations in the scan loop. */
export function cordMaskPower(
  hp: Scene['heartPose'], mask: number, hx: number, hy: number, hz: number,
  dhx: number, dhy: number, dhz: number, pxH: number, pyH: number, pzH: number,
  nx: number, ny: number, nz: number, dr: number, dl: number, lens: number, rxK: number,
): number {
  const { chordae: ch, mitralChordBoost } = hp.valves;
  let power = 0;
  for (; mask; mask &= mask - 1) {
    const i = 31 - Math.clz32(mask & -mask);
    const o = i * CHORD_STRIDE;
    const x = hx - hp.swingX - ch[o]!;
    const y = hy - ch[o + 1]!;
    const z = hz - ch[o + 2]!;
    const vx = ch[o + 3]! - ch[o]!, vy = ch[o + 4]! - ch[o + 1]!, vz = ch[o + 5]! - ch[o + 2]!;
    const fibre = cordBeamPower(
      x * dhx + y * dhy + z * dhz, x * pxH + y * pyH + z * pzH, x * nx + y * ny + z * nz,
      vx * dhx + vy * dhy + vz * dhz, vx * pxH + vy * pyH + vz * pzH, vx * nx + vy * ny + vz * nz,
      2 * ch[o + 6]!, dr, dl, lens, rxK, hp.state.contraction,
    );
    power += cordScatterPower(fibre, i, mitralChordBoost);
  }
  return power;
}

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

/** Opposite transverse circulation in the two chambers, with the same
 * advected, seeded perturbation as Pass B. */
function secTexture(x: number, y: number, z: number, shift: number, st: Structure, lattice: Uint8Array): number {
  const lv = st === Structure.LvCavity;
  const sx = (lv ? -x : x) * SEC_FREQ + shift * (lv ? SEC_DRIFT_X : SEC_DRIFT_Y);
  const sy = y * SEC_FREQ - shift * SEC_DRIFT_Y;
  const bend = latticeNoise3(
    x * 0.45 + 0.25 * acousticCos(sy), y * 0.45 + 0.25 * acousticSin(sx), z * 0.45, lattice,
  ) - 0.5;
  return secFilaments(sx, sy, z * SEC_FREQ, bend, st);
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

/**
 * The IVC classifier resolves distance to the inner wall on both sides
 * of the blood–wall interface. Complete the wall's linear tent
 * across those two samples. Check the outward neighbour before depositing
 * any pressure so the hepatic and atrial mouths remain open. The cursor
 * determines the sampling pitch, the transmit beam the specular incidence.
 */
function ivcBloodFace(
  q: TissueSample, nd: number, pitch: number, step: number,
  x: number, y: number, z: number, dx: number, dy: number, dz: number,
  classify: ReturnType<typeof sceneClassifier>, other: TissueSample,
): number {
  const width = Math.abs(pitch * step);
  if (q.sdf > 0 || -q.sdf >= width) return 0;
  const offset = Math.sign(pitch) * step;
  if (!classify(x + offset * dx, y + offset * dy, z + offset * dz, other) ||
      other.structure !== Structure.Ivc || other.tissue !== Tissue.VesselWall) return 0;
  return IVC_SPECULAR_SCALE * SPECULAR_GAIN * TISSUE_PROPS[Tissue.VesselWall]!.specular *
    (1 + q.sdf / width) * wallInterfaceEcho(0, nd, step, 0);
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
  private lungRange = new Float32Array(0);
  private lungPath = new Float32Array(0);
  private lungWall = new Float32Array(0);
  private lungPlGain = new Float32Array(0);
  private lungRevGain = new Float32Array(0);
  private lineDhz = new Float32Array(0);
  /** Central-plane membrane pressure, read only on IAS cells in beamMarch. */
  private iasGain = new Float32Array(0);
  private mmode = new MmodeLineBuffers();
  private mmodeLung?: MmodePleuralRays;
  private ammLatCells = new Float32Array(0);
  private ammPath = new AmmPath();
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
    out.amplitudeAvailable = true;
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
      this.iasGain = new Float32Array(n);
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
      this.lungRange = new Float32Array(spec.lines);
      this.lungPath = new Float32Array(spec.lines);
      this.lungWall = new Float32Array(spec.lines);
      this.lungPlGain = new Float32Array(spec.lines);
      this.lungRevGain = new Float32Array(spec.lines);
      this.lungCoh = new Float32Array(spec.lines);
      this.lineDhz = new Float32Array(spec.lines);
    }
    this.lungEntry.fill(-1);
    this.lungRange.fill(-1);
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
        doppler,
        out.amplitude, // unused until envelope detection: T11 local loss then pencil pressure
      );
    }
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
      { st: out.structure, lineDhz: this.lineDhz, iasGain: this.iasGain },
      this.lungPlGain,
      this.lungRevGain,
      { fraction: mineral, doppler, fundamental: out.amplitude, frequencyMHz: scene.physics.frequencyMHz, fAtten: ctx.fAtten },
      ctx.harm ? { frequencyMHz: scene.physics.frequencyMHz, direct: this.tmpIm } : undefined,
      { range: this.lungRange, path: this.lungPath, wall: this.lungWall },
    );
    drawLungFrame(ctx, {
      entry: this.lungEntry, range: this.lungRange, echo: this.lungEntryEcho, coherence: this.lungCoh,
      path: this.lungPath, wall: this.lungWall, primaryGain: this.lungPlGain, reverbGain: this.lungRevGain,
    }, this.lungShare, out.tissue, out.transmission, looks, this.re, this.im, undefined, kernels.coherentPeakScale, out.structure);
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
   * the tissue phasor on a beam-aligned lattice. Thin structures are integrated
   * across the lateral and elevational aperture before envelope detection.
   * The denser quadrature is for convergence tests.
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
    quadrature: 5 | 9 = 5,
    dopplerTransmission?: Float32Array,
  ): void {
    const spec: PolarFrameSpec = { ...frame, samples, elevationSamples: 1 };
    const k = this.lineKernels(scene, frame, samples);
    const ctx = this.prepare(scene, beam, spec);
    ctx.line = this.mmode.prepare(samples, k, beam, scene.heart.frame, theta, pulse);
    ctx.line.quadrature = quadrature;
    ctx.line.dopplerTransmission = dopplerTransmission;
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
   * and reads two-way loss from a synchronous 2D polar frame or a fresh sparse radial march.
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
    const mPulse = mmodeClutterClock(physics, line.bloodCells);
    const drSpecValve = Math.max(ds, Math.min(kFrame.frameDr, 0.055));
    const specValveScale =
      drSpecValve > ds
        ? kFrame.specular * Math.min(1, (ds / drSpecValve) * 1.45)
        : kFrame.specular;
    const dTheta = frameSpec.sectorRad / frameSpec.lines;
    const focus = frameSpec.focusCm;
    const myoIb = Math.pow(10, heart.anatomy.lv.myocardialBackscatterDb / 20);
    const relativeThickness = heart.lv.lvpwd / heart.lv.rMax;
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
    const path = hasFrame ? polarFrame : this.ammPath.trace(ctx, frameSpec, p0, p1, classifyAt);
    const fSpec = path.spec;
    const fLines = fSpec.lines;
    const fSamples = fSpec.samples;
    const fTr = path.transmission;
    const fTi = path.tissue;

    const lookupPolar = (field: Float32Array, thetaBeam: number, rBeam: number): number => {
      const lPos = ((thetaBeam + fSpec!.sectorRad / 2) / fSpec!.sectorRad) * fLines - 0.5;
      const sPos = (rBeam / fSpec!.depthCm) * fSamples - 0.5;
      const l0 = Math.max(0, Math.min(fLines - 1, Math.floor(lPos)));
      const l1 = Math.min(fLines - 1, l0 + 1);
      const s0 = Math.max(0, Math.min(fSamples - 1, Math.floor(sPos)));
      const s1 = Math.min(fSamples - 1, s0 + 1);
      const wl = Math.max(0, Math.min(1, lPos - l0));
      const ws = Math.max(0, Math.min(1, sPos - s0));
      const t00 = field[l0 * fSamples + s0]!;
      const t10 = field[l1 * fSamples + s0]!;
      const t01 = field[l0 * fSamples + s1]!;
      const t11 = field[l1 * fSamples + s1]!;
      const t0 = t00 + (t10 - t00) * wl;
      const t1 = t01 + (t11 - t01) * wl;
      return t0 + (t1 - t0) * ws;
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
      const softR = Math.max(
        TRANSMISSION_FLOOR,
        lineDrop * softTissueTransmission(rBeam, physics.frequencyMHz, harm),
      );

      const transmission = Math.max(TRANSMISSION_FLOOR, lookupPolar(fTr, thetaBeam, rBeam));

      let liF = 0;
      let siF = 0;
      let frameIsLung = false;
      if (fTi.length === fLines * fSamples) {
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

      if (frameIsLung || (!hasFrame && localIsLung)) {
        // A lung return arrives along the radial path, not along the arbitrary
        // M cursor. Leave it out of the cursor's axial convolution below.
        re[si] = im[si] = 0;
        st[si] = Structure.Lung;
        tr[si] = 0;
        ti[si] = Tissue.Lung;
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
      if (tissue === Tissue.Fibrous && s.structure === Structure.Liver) sigma *= PORTAL_CUFF_DIFFUSE;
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
      const isAscAo = s.structure === Structure.AscendingAorta;
      const vascular = tissue === Tissue.VesselWall && s.structure !== Structure.AorticRoot;
      const connective = inHeart && (tissue === Tissue.Valve || (vascular && !isAscAo) || tissue === Tissue.Fibrous);
      const rvWall = s.structure === Structure.RvWall;
      const annulus = s.structure === Structure.MitralAnnulus;
      if (inHeart && (rvWall || tissue === Tissue.Valve || annulus)) {
        let incidence = nd * nd;
        if (s.structure === Structure.MitralPosterior || s.structure === Structure.MitralAnterior) {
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
        // Apposed lunules scatter as a single layer at grazing incidence.
        // Their overlapping projected area diminishes as the cusps part.
        if (s.structure === Structure.AorticValve && (s.membraneCm ?? 0) > 0)
          sigma *= 1 - 0.40 * g2 * (1 - avOpenRaw);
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
        if (s.structure === Structure.InteratrialSeptum) {
          const anchors = anchorsCached(heart);
          const gain = fossaEchoGain(s.my - anchors.fossaY,
            s.mz - anchors.fossaZ - IAS_FOSSA_DESCENT_SHARE * scene.heartPose.zAnn, nd * nd);
          sigma *= gain;
          reflection *= gain;
        }
      }
      if (inHeart && ((tissue === Tissue.Myocardium && s.structure === Structure.PulmonaryVein) ||
          (vascular && s.structure === Structure.Svc))) {
        const sleeve = venousSleeveGain(s.mz);
        sigma *= sleeve;
        reflection *= sleeve;
      }
      if (vascular && (inHeart || s.structure === Structure.DescendingAorta)) {
        const vesselInc = GREAT_VESSEL_GRAZING_FLOOR + (1 - GREAT_VESSEL_GRAZING_FLOOR) * (nd * nd);
        if (
          s.structure === Structure.BrachiocephalicArtery ||
          s.structure === Structure.LeftCommonCarotid ||
          s.structure === Structure.LeftSubclavian
        ) {
          sigma *= ARCH_BRANCH_DIFFUSE_SCALE * vesselInc;
          reflection *= ARCH_BRANCH_SPECULAR_SCALE;
        } else if (s.structure === Structure.AscendingAorta) {
          const ascInc = 0.84 + 0.16 * (nd * nd);
          sigma *= 0.96 * ascInc;
          reflection *= 0.85;
        } else if (s.structure === Structure.AorticArch) {
          sigma *= GREAT_VESSEL_DIFFUSE_SCALE * vesselInc;
          reflection *= GREAT_VESSEL_SPECULAR_SCALE;
        } else if (s.structure === Structure.Ivc) {
          sigma *= 0.8 + 0.2 * vesselInc;
          reflection *= IVC_SPECULAR_SCALE;
        } else if (s.structure === Structure.DescendingAorta) {
          sigma *= arterialWallGain(nd * nd, 0);
        } else if (s.structure === Structure.PulmonaryArtery) {
          sigma *= GREAT_VESSEL_DIFFUSE_SCALE * arterialWallGain(nd * nd, 1);
          reflection *= GREAT_VESSEL_SPECULAR_SCALE;
        } else if (s.structure === Structure.Svc) {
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
          bundle = LIVER_GRAIN_SCALE;
          const fine = latticeNoise3(
            hx * LIVER_FINE_FREQ + LIVER_FX,
            hy * LIVER_FINE_FREQ + LIVER_FY,
            hz * LIVER_FINE_FREQ + LIVER_FZ,
            latB,
          );
          contrastDb += (fine - 0.5) * LIVER_FINE_DB;
          const lobule = latticeNoise3(
            hx * LIVER_LOBULAR_FREQ, hy * LIVER_LOBULAR_FREQ, hz * LIVER_LOBULAR_FREQ, latA,
          );
          diffuseExtraDb += (lobule - 0.5) * LIVER_LOBULAR_DB;
        } else if (isLvMyo) {
          if (wallIb > myoIb) {
            const f = SEPTAL_DISARRAY_FREQ;
            const db = septalDisarrayDb(myoIb, wallIb, s.transmural, latticeNoise3(hx * f, hy * f, hz * f, latA));
            diffuseExtraDb += db;
            bundle += SEPTAL_GLINT_PER_DB * Math.max(0, db);
          }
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
            const local = lvLocalTransmission(nd * nd, dhz, s.transmural,
              s.structure === Structure.LvWallLateral ? 1 : 0, -s.mz / heart.lv.lengthCm, macro, relativeThickness);
            sigma *= local;
            reflection *= local;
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
          if (s.structure === Structure.SuperiorMediastinum) diffuseExtraDb += (patch - 0.5) * 5 - 2;
          if (s.structure === Structure.None && tissue === Tissue.Fat) diffuseExtraDb += CRURAL_DIFFUSE_DB;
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
      if (tissue === Tissue.Chordae) {
        sigma *= 1 + s.extraReflect;
        reflection *= 1 + s.extraReflect;
      } else if (s.extraReflect > 0) {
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
      if (s.structure === Structure.Ivc && tissue === Tissue.Blood && s.sdf > -ds) {
        const pitch = segUx * (s.nx * latH.x + s.ny * latH.y + s.nz * latH.z) +
          segUy * (s.nx * fwdH.x + s.ny * fwdH.y + s.nz * fwdH.z);
        specular = ivcBloodFace(s, nd, pitch, ds, px, py, pz,
          beam.lateral.x * segUx + beam.forward.x * segUy,
          beam.lateral.y * segUx + beam.forward.y * segUy,
          beam.lateral.z * segUx + beam.forward.z * segUy, classifyAt, this.sample2);
      }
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
          sec = ctx.secLv * secVentricularGain(lvApex);
        }
        if (sec > 0) {
          const mv = scene.heartPose.valves.mitral;
          const dmx = hx - scene.heartPose.swingX - mv.cx;
          const dmy = hy - mv.cy;
          const dmz = s.structure === Structure.LvCavity ? 0 : hz - scene.heartPose.zAnn;
          const keep = secOrificeKeep(ctx.secShear, dmx * dmx + dmy * dmy + dmz * dmz);
          sigma += sec * keep * SEC_GAIN * secTexture(hx, hy, hz, ctx.secShift, s.structure, latC);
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
        if (fTi.length === fLines * fSamples) {
          const baseF = liF * fSamples;
          const fSt = path.structure;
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
          trAmmEcho *= retroAtrialGain(transmission, softRefAmm, dhz, rBeam, 0.55);
        } else if (isPeriTarget && ammWall > 0 && !ammSeenFluid) {
          const softRefAmm = Math.max(TRANSMISSION_FLOOR, softAtAmm * ammWall);
          trAmmEcho = transmission * periBloodEnhanceGain(transmission, softRefAmm, dhz);
          if (tissue === Tissue.Pericardium || s.structure === Structure.PericardialFat)
            trAmmEcho *= retroAtrialGain(transmission, softRefAmm, dhz, rBeam, 0.55);
        } else if (isPeriTarget && ammSeenFluid && tissue !== Tissue.Blood) {
          // Match the parietal return in the 2D beam march and M-mode. The
          // attenuation history follows this radial beam, not the AMM cursor.
          const softRefAmm = Math.max(TRANSMISSION_FLOOR, ammWall > 0 ? softAtAmm * ammWall : softAtAmm);
          trAmmEcho = transmission * effusionEnhanceCap(transmission, softRefAmm);
        }
      }

      if (harm) trAmmEcho *= harmonicEchoGain(transmission / lineDrop, rBeam, ctx.spec.focusCm, physics.frequencyMHz);
      const parenchyma = tissue === Tissue.Myocardium || tissue === Tissue.Muscle ||
        (tissue === Tissue.Liver && s.structure === Structure.Liver);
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

    // Sample the linear polar envelope once, including the true pleural PSF,
    // incidence, partial aperture and multiples, even on a tangential cursor.
    // When no matching frame is available, trace each needed radial line once
    // on demand. The segment's angle is monotonic, so a single line suffices.
    const envelope = hasFrame && polarFrame.amplitudeAvailable !== false ? polarFrame.amplitude : null;
    let radial: PolarFrame | undefined;
    let lastLi = -1;
    for (let si = 0; si < samples; si++) {
      if (ti[si] !== Tissue.Lung && !(envelope && ti[si] === Tissue.Pericardium)) continue;
      const t = (si + 0.5) / samples;
      const x = p0.xCm + (p1.xCm - p0.xCm) * t;
      const y = p0.yCm + (p1.yCm - p0.yCm) * t;
      const r = Math.hypot(x, y), theta = Math.atan2(x, y);
      if (envelope) {
        // The preceding pericardial bins also receive the pleural PSF.
        // Reuse that mixed echo only when both radial samples identify
        // the same surface, never over fluid or a moving cardiac wall.
        if (ti[si] === Tissue.Pericardium && polarFrame && fSpec) {
          const l = Math.max(0, Math.min(fLines - 1, Math.floor((theta / fSpec.sectorRad + 0.5) * fLines)));
          const k = Math.min(fSamples - 1, Math.floor(r / fSpec.depthCm * fSamples));
          const j = l * fSamples + k;
          const end = Math.min(fSamples - 1, k + kFrame.reference.axialRadius + 1);
          if (polarFrame.tissue[j] !== Tissue.Pericardium || polarFrame.structure[j] !== st[si] ||
              polarFrame.tissue[l * fSamples + end] !== Tissue.Lung) continue;
        }
        if (ti[si] === Tissue.Lung) {
          // Preserve the acquired cell average at the steep first pleural
          // echo. Interpolation through a pre-pleural bin changes the
          // integrated curtain energy as the AMM pitch and start vary.
          const line = Math.max(0, Math.min(fLines - 1, (theta / fSpec.sectorRad + 0.5) * fLines - 0.5));
          const k = Math.max(0, Math.min(fSamples - 1, Math.floor(r / fSpec.depthCm * fSamples)));
          const l = Math.floor(line), a = l * fSamples + k, b = Math.min(fLines - 1, l + 1) * fSamples + k;
          amp[si] = fTi[a] !== Tissue.Lung ? envelope[b]! : fTi[b] !== Tissue.Lung ? envelope[a]!
            : envelope[a]! + (envelope[b]! - envelope[a]!) * (line - l);
        } else amp[si] = lookupPolar(envelope, theta, r);
        continue;
      }
      const li = Math.max(0, Math.min(frameSpec.lines - 1, Math.floor((theta / frameSpec.sectorRad + 0.5) * frameSpec.lines)));
      radial ??= allocPolarFrame({ ...frameSpec, lines: 1, samples: frameLineSamples, elevationSamples: 1 });
      if (li !== lastLi) {
        const ray = ((li + 0.5) / frameSpec.lines - 0.5) * frameSpec.sectorRad;
        this.renderMmodeLine(scene, beam, frameSpec, frameLineSamples, ray, pulse,
          radial.amplitude, radial.structure, radial.transmission, radial.tissue);
        lastLi = li;
      }
      const pos = Math.max(0, Math.min(frameLineSamples - 1, r / drFrameLine - 0.5));
      const i = Math.floor(pos);
      const a = radial.amplitude[i]!, b = radial.amplitude[Math.min(i + 1, frameLineSamples - 1)]!;
      amp[si] = a + (b - a) * (pos - i);
    }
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
    dopplerFill: Float32Array | null = null,
    fundamental: Float32Array | null = null,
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
    const mPulse = line ? mmodeClutterClock(ctx.scene.physics, line.bloodCells) : 0;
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
    const [screenRe, screenIm] = line ? [1, 0] :
      chestWallScreen(beam, theta, ctx.scene.thorax.chestWall, ctx.scene.physics);
    // the LV myocardium's backscatter over normal, as an amplitude (decision 267)
    const myoIb = Math.pow(10, heart.anatomy.lv.myocardialBackscatterDb / 20);
    const relativeThickness = heart.lv.lvpwd / heart.lv.rMax;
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
    let txLine = lineDrop;
    const cmmTr = line?.dopplerTransmission;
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
    /** Classify a torso point into `q`: 0 outside the body, 1 thorax, 2 heart (anterior lung wins over the heart). */
    const classifyAt = sceneClassifier(ctx.scene);
    let centralIasGain = 1;
    /** Incoherent backscatter σ and coherent specular echo of a classified sample, before attenuation. */
    const acoustic = (
      q: TissueSample,
      inH: boolean,
      centralPlane: boolean,
      range: number,
      a: { sigma: number; spec: number; bundle: number },
    ): void => {
      if (centralPlane) centralIasGain = 1;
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
      let echoGap = q.sdf;
      let applyMyoIb = false;
      if (q.tissue === Tissue.Blood && harm) sigma *= BLOOD_HARMONIC_SIGMA;
      if (q.tissue === Tissue.Fibrous && q.structure === Structure.Liver) sigma *= PORTAL_CUFF_DIFFUSE;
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
          if (!line && isLvCompact) {
            const incidence = sc > 0 ? 0.5 * nd * nd + 0.25 * (ndP * ndP + ndM * ndM) : nd * nd;
            gMyo *= lvProjectionGain(incidence, dhz, q.structure === Structure.LvWallSeptal ? 1 : 0, q.transmural);
          }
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
      const isAscAo = q.structure === Structure.AscendingAorta;
      const vascular = q.tissue === Tissue.VesselWall && q.structure !== Structure.AorticRoot;
      const connective = cardiacB && (q.tissue === Tissue.Valve || (vascular && !isAscAo) || q.tissue === Tissue.Fibrous);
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
        // Apposed lunules scatter as a single layer at grazing incidence.
        // Their overlapping projected area diminishes as the cusps part.
        if (q.structure === Structure.AorticValve && (q.membraneCm ?? 0) > 0)
          sigma *= 1 - 0.40 * g2 * (1 - avOpenRaw);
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
        if (q.structure === Structure.InteratrialSeptum) {
          const anchors = anchorsCached(heart);
          const gain = fossaEchoGain(q.my - anchors.fossaY,
            q.mz - anchors.fossaZ - IAS_FOSSA_DESCENT_SHARE * ctx.scene.heartPose.zAnn, incidence);
          sigma *= gain;
          reflection *= gain;
          if (centralPlane) centralIasGain = gain;
        }
      }
      if (cardiacB && ((q.tissue === Tissue.Myocardium && q.structure === Structure.PulmonaryVein) ||
          (vascular && q.structure === Structure.Svc))) {
        const sleeve = venousSleeveGain(q.mz);
        sigma *= sleeve;
        reflection *= sleeve;
      }
      if (vascular && (cardiacB || q.structure === Structure.DescendingAorta)) {
        const incidence = sc > 0 ? 0.5 * nd * nd + 0.25 * (ndP * ndP + ndM * ndM) : nd * nd;
        const vesselInc = GREAT_VESSEL_GRAZING_FLOOR + (1 - GREAT_VESSEL_GRAZING_FLOOR) * incidence;
        if (
          q.structure === Structure.BrachiocephalicArtery ||
          q.structure === Structure.LeftCommonCarotid ||
          q.structure === Structure.LeftSubclavian
        ) {
          sigma *= ARCH_BRANCH_DIFFUSE_SCALE * vesselInc;
          reflection *= ARCH_BRANCH_SPECULAR_SCALE;
        } else if (q.structure === Structure.AscendingAorta) {
          const ascInc = 0.84 + 0.16 * incidence;
          sigma *= 0.96 * ascInc;
          reflection *= 0.85;
        } else if (q.structure === Structure.AorticArch) {
          sigma *= GREAT_VESSEL_DIFFUSE_SCALE * vesselInc;
          reflection *= GREAT_VESSEL_SPECULAR_SCALE;
        } else if (q.structure === Structure.Ivc) {
          sigma *= 0.8 + 0.2 * vesselInc;
          reflection *= IVC_SPECULAR_SCALE;
        } else if (q.structure === Structure.DescendingAorta) {
          sigma *= arterialWallGain(incidence, 0);
        } else if (q.structure === Structure.PulmonaryArtery) {
          sigma *= GREAT_VESSEL_DIFFUSE_SCALE * arterialWallGain(incidence, 1);
          reflection *= GREAT_VESSEL_SPECULAR_SCALE;
        } else if (q.structure === Structure.Svc) {
          sigma *= GREAT_VESSEL_DIFFUSE_SCALE;
          reflection *= GREAT_VESSEL_SPECULAR_SCALE;
        }
      }
      if (q.tissue === Tissue.Pericardium) {
        const incidence = sc > 0 ? 0.5 * nd * nd + 0.25 * (ndP * ndP + ndM * ndM) : nd * nd;
        const periReg = pericardiumRegionalGain(q.mz, ctx.scene.heartPose.lengthNow, ctx.scene.heartPose.effusion, dhz);
        sigma *= laminarDiffuseGain(Math.sqrt(incidence), PERI_DIFFUSE_FLOOR, PERI_LAMINAR_GAIN) * periReg;
        if (!line) sigma *= pericardialProjectionGain(incidence);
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
          a.bundle = LIVER_GRAIN_SCALE;
          const fine = latticeNoise3(
            hx * LIVER_FINE_FREQ + LIVER_FX,
            hy * LIVER_FINE_FREQ + LIVER_FY,
            hz * LIVER_FINE_FREQ + LIVER_FZ,
            latB,
          );
          contrastDb += (fine - 0.5) * LIVER_FINE_DB;
          const lobule = latticeNoise3(
            hx * LIVER_LOBULAR_FREQ, hy * LIVER_LOBULAR_FREQ, hz * LIVER_LOBULAR_FREQ, latA,
          );
          diffuseExtraDb += (lobule - 0.5) * LIVER_LOBULAR_DB;
        } else if (isLvMyo) {
          if (wallIb > myoIb) {
            const f = SEPTAL_DISARRAY_FREQ;
            const db = septalDisarrayDb(myoIb, wallIb, q.transmural, latticeNoise3(hx * f, hy * f, hz * f, latA));
            diffuseExtraDb += db;
            a.bundle += SEPTAL_GLINT_PER_DB * Math.max(0, db);
          }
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
            const incidence = sc > 0 ? 0.5 * nd * nd + 0.25 * (ndP * ndP + ndM * ndM) : nd * nd;
            const local = lvLocalTransmission(incidence, dhz, q.transmural,
              q.structure === Structure.LvWallLateral ? 1 : 0, -q.mz / heart.lv.lengthCm, macro, relativeThickness);
            sigma *= local;
            reflection *= local;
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
            if (!line) {
              // In the inner half the classifier stores −wallT. Reconstruct
              // distance to the compact boundary only for the echo tent.
              echoGap *= q.transmural;
              reflection *= endocardialFacetGain(trab);
            }
          }
        } else if (!inH && (q.tissue === Tissue.Fat || q.tissue === Tissue.Muscle)) {
          const fascia = latticeNoise3(
            q.mx * FASCIA_LAT_SCALE * FAT_FASCIA_FREQ + FAT_FX,
            q.my * FASCIA_LAT_SCALE * FAT_FASCIA_FREQ + FAT_FY,
            q.mz * FASCIA_DEPTH_SCALE * FAT_FASCIA_FREQ + FAT_FZ,
            latA,
          );
          if (q.structure === Structure.SuperiorMediastinum) diffuseExtraDb += (patch - 0.5) * 5 - 2;
          if (q.structure === Structure.None && q.tissue === Tissue.Fat) diffuseExtraDb += CRURAL_DIFFUSE_DB;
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
      if (q.tissue === Tissue.Chordae) {
        // Fibrotic collagen strengthens both returns without painting cusp nodules.
        sigma *= 1 + q.extraReflect;
        reflection *= 1 + q.extraReflect;
      } else if (q.extraReflect > 0) {
        const calcRamp =
          line && q.structure === Structure.AorticValve
            ? smoothstep(0.15, 0.35, q.extraReflect)
            : 0;
        const calcGain = CALCIUM_GAIN * (1 - 0.44 * calcRamp);
        // Unresolved cusp nodules add incoherently. Convert their visible scattering
        // power fraction to RMS pressure, independently of the mineral path.
        const cusp = !line && q.structure === Structure.AorticValve && (q.membraneCm ?? 0) > 0;
        const strength = cusp ? Math.sqrt(q.extraReflect) : q.extraReflect;
        // A single cusp surface coordinate can correspond to several voxels
        // across a boss. Resolve their facets along the local normal as well.
        const gap = q.thinCm && (q.structure === Structure.MitralAnterior || q.structure === Structure.MitralPosterior)
          ? q.sheetGap! : q.sdf;
        const facets = line && q.structure !== Structure.AorticValve ? 1 : calciumFacetGain(latticeNoise3(
          (q.mx + gap * q.nx) * CALCIUM_FACET_FREQ,
          (q.my + gap * q.ny) * CALCIUM_FACET_FREQ,
          (q.mz + gap * q.nz) * CALCIUM_FACET_FREQ,
          latC,
        ));
        sigma +=
          strength *
          calcGain * facets *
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
        const useCore = (!line || !ctx.scene.testHeartClassifier) && q.thinCm &&
          (q.structure === Structure.MitralAnterior || q.structure === Structure.MitralPosterior);
        const absSdf = Math.abs(useCore ? q.sheetGap! : echoGap);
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
              // The search margin is conservative. Outside a thin sheet,
              // fade the unresolved return within a single axial cell
              // plus the true half-thickness, not the whole margin.
              const envelope = 1 - smoothstep(0, Math.min(SHEET_MARGIN_CM, dr + 0.5 * h), gap);
              const scatter = TISSUE_PROPS[Tissue.Valve]!.reflect * LEAFLET_DIFFUSE_FLOOR * envelope * strength;
              sigma = Math.sqrt(sigma * sigma + fill * scatter * scatter);
            } else {
              let gain = q.structure === Structure.AorticValve ? strength : 1;
              // A nearly en-face leaflet can land several scan lines away
              // on an elevation tap. Taper a second copy once its parallax
              // exceeds both the sheet thickness and an in-plane cell.
              if (mv && !centralPlane && heart.anatomy.mitral.calcification === 0) {
                const cell = Math.max(h, Math.sqrt(12) * membraneSigma(ne, nb, dr, range * dTheta, 0));
                gain = 1 - smoothstep(cell, 2 * cell, e * Math.abs(ne));
              }
              // Collagen below one resolution cell scatters less
              // diffusely at grazing incidence. Preserve the specular
              // interfaces and the response of mineralized deposits.
              const projected = leaflet && !q.extraReflect ? 0.75 + 0.25 * Math.abs(nb) : 1;
              // Independent scatterers add in power with cusp thickness.
              // The coherent interface and the parallax taper act on pressure.
              let diffusePower = q.structure === Structure.AorticValve ? gain : gain * gain;
              // Once the leaflets separate, aligned fibres in a thin
              // lamella add as pressure over its projected area. Keep
              // the bulk response of apposed or mineralized leaflets.
              if (mv) {
                const open = smoothstep(0.15, 0.55, ctx.scene.heartPose.valves.mitral.open);
                diffusePower *= 1 - open * softMitral * (1 - fill * projected);
              } else if (q.structure === Structure.AorticValve && !q.extraReflect) {
                // A tensioned, open cusp loses part of the coherent return
                // across the unoccupied fraction of the resolution cell.
                const open = smoothstep(0.15, 0.85, ctx.scene.heartPose.state.avOpen);
                const pressure = 1 - 0.25 * open * (1 - fill * projected);
                diffusePower *= pressure * pressure;
                gain *= pressure;
              }
              sigma *= Math.sqrt(diffusePower * fill * projected);
              specular *= gain * fill * membraneFaceGain(h * nb, rxK);
            }
          }
        }
        // A chord replaces the elevation sum on direct hits. In adjacent
        // blood keep the blood motion and add the unresolved fibre power.
        const mask = q.cordMask ?? 0;
        if (centralPlane && mask && (cord || q.structure === Structure.LvCavity || q.structure === Structure.RvCavity)) {
          const power = cordMaskPower(
            ctx.scene.heartPose, mask, emitter.x + range * dhx, emitter.y + range * dhy, emitter.z + range * dhz,
            dhx, dhy, dhz, pxH, pyH, pzH, nrmH.x, nrmH.y, nrmH.z,
            dr, range * dTheta, sliceHalfWidthCm(range) * lensSigmaRatio, rxK,
          );
          // Bound by a full cell and count a direct capsule only once.
          const scatter = TISSUE_PROPS[Tissue.Chordae]!.reflect;
          const partial = Math.min(1, power) * scatter * scatter;
          sigma = Math.sqrt(cord ? Math.max(sigma * sigma, partial) : sigma * sigma + partial);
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
    const volume = line && !ctx.scene.testHeartClassifier ? mmodeBeam(ctx, theta, line.quadrature ?? 5) : null;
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
      const px = ox + dx * r,
        py = oy + dy * r,
        pz = oz + dz * r;
      if (cmmTr) cmmTr[idx] = txLine;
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
      st[idx] = s.structure;
      tr[idx] = transmission;
      ti[idx] = tissue;
      if (heartFlag && inHeart) {
        heartFlag[idx] = 1;
      }
      // the LV segment of the tissue the beam crosses here (decision 152), from the same sample as the structure
      if (sg) sg[idx] = s.segment;
      if (tissue === Tissue.Lung) {
        // Resolve the crossing in the same scene as the centre, including the cardiac
        // recess. Parallel finite differences also resolve out-of-plane obliquity.
        const isLung = (depth: number, lat = 0, elev = 0) =>
          classifyAt(ox + dx * depth + pxT * lat + nX * elev,
            oy + dy * depth + pyT * lat + nY * elev,
            oz + dz * depth + pzT * lat + nZ * elev, s2) !== 0 && s2.tissue === Tissue.Lung;
        const lungEntryR = refinePleuralRange(r, dr, isLung);
        const entryCos = pleuralIncidenceAt(lungEntryR, isLung);
        const lungCoherence = pleuralCoherence(entryCos);
        let entryEcho = 1;
        if (s.structure === Structure.Lung) {
          const { heart, thorax } = ctx.scene;
          const x = ox + dx * lungEntryR, y = oy + dy * lungEntryR, z = oz + dz * lungEntryR;
          const h = torsoToHeart(heart.frame, { x, y, z });
          const recess = leftPosteriorPleuralRecess(h.x, h.y, h.z, heart.lv.lengthCm);
          entryEcho = lungBoundaryEchoWeight(thorax, x, y, z, recess);
        }
        if (!line) {
          this.lungEntry[li] = si;
          this.lungRange[li] = lungEntryR;
          this.lungCoh[li] = lungCoherence;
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
        // Match the 2D aperture on the frame grid even when M samples are finer.
        // Only the part from the last pre-pleural bin onwards is needed. Once a
        // pencil is blocked it stays blocked, even if it intersects heart later.
        const frameDr = lk!.frameDr;
        const first = (Math.ceil(lungEntryR / frameDr - 0.5) + 0.5) * frameDr;
        const prev = Math.max(0, first - frameDr);
        const half = (depth: number) => beamWindowHalfLines(depth, focus, dTheta, TX_APERTURE_SPREAD);
        const far = half(spec.depthCm);
        const radius = Math.max(half(prev), far);
        if (this.mmodeLung?.entry.length !== spec.lines) this.mmodeLung = new MmodePleuralRays(spec.lines);
        const rays = this.mmodeLung;
        rays.entry.fill(-1);
        rays.wall.fill(0);
        rays.entry[li] = si;
        rays.range[li] = lungEntryR;
        rays.echo[li] = entryEcho;
        rays.coherence[li] = lungCoherence;
        rays.wall[li] = clutterWall;
        const daScaleQ = descAortaScale(ctx.scene.thorax, ctx.scene.heartPose.state.aorticPressure);
        const hfQ = heart.frame;
        const customHeart = !!ctx.scene.testHeartClassifier;
        const coarseDr = 3 * frameDr;
        const lo = Math.max(0, li - radius), hi = Math.min(spec.lines - 1, li + radius);
        for (let q = lo; q <= hi; q++) {
          if (q === li) continue;
          const j = q - li;
          const c = Math.cos(theta + j * dTheta), snQ = Math.sin(theta + j * dTheta);
          const qx = beam.forward.x * c + beam.lateral.x * snQ;
          const qy = beam.forward.y * c + beam.lateral.y * snQ;
          const qz = beam.forward.z * c + beam.lateral.z * snQ;
          const lx = beam.lateral.x * c - beam.forward.x * snQ;
          const ly = beam.lateral.y * c - beam.forward.y * snQ;
          const lz = beam.lateral.z * c - beam.forward.z * snQ;
          const hit = (d: number, lat = 0, elev = 0) => {
            const px = ox + qx * d + lx * lat + nX * elev;
            const py = oy + qy * d + ly * lat + nY * elev;
            const pz = oz + qz * d + lz * lat + nZ * elev;
            if (!customHeart) {
              if (isAnteriorLung(ctx.scene.thorax, px, py, pz)) return true;
              const hx = (px - hfQ.origin.x) * hfQ.ex.x + (py - hfQ.origin.y) * hfQ.ex.y + (pz - hfQ.origin.z) * hfQ.ex.z;
              const hy = (px - hfQ.origin.x) * hfQ.ey.x + (py - hfQ.origin.y) * hfQ.ey.y + (pz - hfQ.origin.z) * hfQ.ey.z;
              const hz = (px - hfQ.origin.x) * hfQ.ez.x + (py - hfQ.origin.y) * hfQ.ez.y + (pz - hfQ.origin.z) * hfQ.ez.z;
              const rec = leftPosteriorPleuralRecess(hx, hy, hz, heart.lv.lengthCm);
              // Monotonicity theorem: aroundHeart & anteriorCorridor in classifyThorax are monotonic
              // increasing in heartDistCm, so if heartDistCm=99 is not Lung, no heart distance can be.
              if (!classifyThorax(ctx.scene.thorax, px, py, pz, s2, 99, daScaleQ, rec) || s2.tissue !== Tissue.Lung) {
                return false;
              }
            }
            return classifyAt(px, py, pz, s2) > 0 && s2.tissue === Tissue.Lung;
          };
          for (let d = prev; d < spec.depthCm; d += coarseDr) {
            // A converging beam can lose an outer pencil before that pencil hits lung.
            if (Math.abs(j) > far && Math.abs(j) > half(d)) break;
            if (!hit(d)) continue;
            while (d > frameDr && hit(d - frameDr)) d -= frameDr;
            const rp = refinePleuralRange(d, frameDr, hit);
            rays.entry[q] = Math.max(0, Math.ceil(rp / dr - 0.5));
            rays.range[q] = rp;
            rays.coherence[q] = pleuralCoherence(pleuralIncidenceAt(rp, hit));
            const x = ox + rp * qx, y = oy + rp * qy, z = oz + rp * qz;
            const h = torsoToHeart(heart.frame, { x, y, z });
            const recess = leftPosteriorPleuralRecess(h.x, h.y, h.z, heart.lv.lengthCm);
            rays.echo[q] = lungBoundaryEchoWeight(ctx.scene.thorax, x, y, z, recess);
            break;
          }
        }
        for (let q = lo; q <= hi; q++) {
          if (rays.entry[q]! < 0) continue;
          const rp = rays.range[q]!;
          const pre = (Math.ceil(rp / frameDr - 0.5) - 0.5) * frameDr;
          const k = half(pre);
          let covered = 0, total = 0;
          for (let j = Math.max(0, q - k); j <= Math.min(spec.lines - 1, q + k); j++) {
            const w = pleuralRayWeight(j - q, k);
            total += w;
            if (rays.entry[j]! >= 0 && rays.range[j]! <= pre) covered += w;
          }
          // Single-line acquisition resolves attenuation along its centre.
          // Transport this prefix to each neighbouring crossing at the local
          // soft-tissue rate. Coupling and aperture loss occur only once.
          const extra = Math.exp(-ATTEN_NP_PER_DB * SOFT_TISSUE_ATTEN_DB * fAtten * (rp - lungEntryR));
          const path = Math.min(1, transmission / lineDrop * extra);
          const t = Math.max(TRANSMISSION_FLOOR, lineDrop * path * (1 - covered / total));
          rays.transmission[q] = t;
          rays.path[q] = path;
          rays.wall[q] = clutterWall;
          const softRef = Math.max(TRANSMISSION_FLOOR, softTransmission * extra * (clutterWall > 0 ? clutterWall : 1));
          if (seenFluid) {
            rays.primaryGain[q] = effusionEnhanceCap(t, softRef);
            rays.reverbGain[q] = Math.sqrt(rays.primaryGain[q]!);
          } else if (clutterWall > 0) {
            const qTheta = theta + (q - li) * dTheta;
            const qDhz = fwdH.z * Math.cos(qTheta) + latH.z * Math.sin(qTheta);
            rays.primaryGain[q] = pleuralBloodEnhanceGain(t, softRef, qDhz, rp, focus)
              * retroAtrialGain(t, softRef, qDhz, rp, 0.85);
            rays.reverbGain[q] = Math.sqrt(periBloodEnhanceGain(t, softRef, qDhz));
          } else {
            rays.primaryGain[q] = rays.reverbGain[q] = 1;
          }
        }
        re.fill(0, si);
        im.fill(0, si);
        st.fill(Structure.Lung, si);
        ti.fill(Tissue.Lung, si);
        tr[si] = rays.transmission[li]!;
        tr.fill(0, si + 1);
        cmmTr?.fill(0, si);
        drawLungFrame(ctx, rays, null, ti, tr, 1, re, im, { li, steer, transmission: rays.transmission });
        break;
      }
      acoustic(s, inHeart, true, r, acA);
      if (!line && s.structure === Structure.InteratrialSeptum) this.iasGain[idx] = centralIasGain;
      let sigma = acA.sigma;
      let specular = acA.spec;
      if (line && s.structure === Structure.Ivc && tissue === Tissue.Blood && s.sdf > -dr) {
        const pitch = s.nx * dhx + s.ny * dhy + s.nz * dhz;
        specular = ivcBloodFace(s, Math.abs(pitch), pitch, dr, px, py, pz, dx, dy, dz, classifyAt, s2);
      }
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
      } else if (line && tissue === Tissue.Chordae && s.thinCm) {
        // A longitudinal chord crossing the pencil returns little energy.
        // Use the physical section and the same angular law as the 2D beam.
        const ne = s.nx * nrmH.x + s.ny * nrmH.y + s.nz * nrmH.z;
        const nb = s.nx * dhx + s.ny * dhy + s.nz * dhz;
        const fill = cordOccupancy(s.sdf, s.thinCm, ne, sliceHalfWidthCm(r) * lensSigmaRatio);
        const gain = cordAngularGain(nb, s.thinCm, rxK);
        sigma *= Math.sqrt(fill) * gain;
        specular *= fill * gain;
      } else if (tissue === Tissue.Chordae && !s.thinCm) {
        // a cord thinner than the slice reads by the fraction of the slice it fills, and takes no elevation average
        // either (decision 227); center elevation plane scales incoherent scatter by sqrt(w)
        const w = cordWeight(s.nx * nrmH.x + s.ny * nrmH.y + s.nz * nrmH.z, sliceHalfWidthCm(r));
        sigma *= Math.sqrt(w);
        specular *= w;
      }
      const integrated = volume && inHeart ? volume(r, s, acoustic) : undefined;
      if (integrated) {
        // The pencil supplies only the volume left over after the thin
        // interfaces. Their complex pressure enters just before the axial PSF.
        const residual = isThinTarget(s) ? 0 : 1 - integrated.fill;
        sigma *= residual;
        specular *= residual;
      }
      const specCentral = specular;
      let mineralFill = integrated ? integrated.mineral : s.mineralFraction;
      // The packet sees the fundamental slice, even while imaging a narrower harmonic slice.
      let txFill = s.mineralFraction;
      const membrane = tissue === Tissue.Valve || tissue === Tissue.Chordae;
      if (nElev > 1 && (!membrane || calcified)) {
        // slice thickness: the beam's elevational width grows away from the focus; backscatter and interface
        // echo are the weighted mean over the slice (¼ ½ ¼ fundamental; THI ramps 0.10/0.80/0.10 near → 0.15/0.70/0.15 far)
        const e = sliceHalfWidthCm(r);
        const wSide = elevSideWeightAt(harm ? 1 : 0, r);
        const wCenter = 1 - 2 * wSide;
        // The central membrane replaces only the echo. Integrate mineral over the actual slice.
        mineralFill *= wCenter;
        const txSide = elevSideWeightAt(0, r);
        txFill *= 1 - 2 * txSide;
        let accS = sigma * wCenter,
          accP = specular * wCenter,
          wsum = wCenter;
        for (let k = -1; k <= 1; k += 2) {
          const kk = classifyAt(px + nX * k * e, py + nY * k * e, pz + nZ * k * e, s2);
          if (kk > 0 && s2.tissue !== Tissue.Lung) {
            mineralFill += wSide * s2.mineralFraction;
            txFill += txSide * s2.mineralFraction;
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
            const isRvSide =
              inH2 &&
              (s.structure === Structure.RvCavity || s.structure === Structure.Rvot) &&
              s2.tissue === Tissue.Myocardium &&
              s2.structure === Structure.RvWall;
            const isAscAoSide =
              inH2 &&
              s.structure === Structure.AscendingAorta &&
              s2.tissue === Tissue.VesselWall &&
              s2.structure === Structure.AscendingAorta;
            if (tissue === Tissue.Blood && (isAoSide || isLaSide || isRaSide || isRvSide || isAscAoSide)) {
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
      // B-mode applies the grazing correction per ray before averaging transmitted pressure.
      // M-mode already integrates mineral occupancy across the aperture. Applying the central
      // normal to that mixture would over-attenuate the whole line behind an oblique cusp.
      if (!line && harm && mineralFill > 0) {
        // Side-only partial volume has no resolved plaque normal on this pencil.
        const incidence = s.mineralFraction > 0 &&
          (s.structure === Structure.AorticValve || s.structure === Structure.MitralAnnulus)
          ? s.nx * dhx + s.ny * dhy + s.nz * dhz : 1;
        mineralFill = harmonicMineralFill(mineralFill, incidence);
      }
      if (mineral) mineral[idx] = mineralFill;
      if (dopplerFill) dopplerFill[idx] = txFill;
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
          sec = ctx.secLv * secVentricularGain(lvApex);
        }
        if (sec > 0) {
          // fresh blood the mitral inflow brings has not aggregated: cleared about the orifice (atrium) or the inflow axis
          const mv = ctx.scene.heartPose.valves.mitral;
          const dmx = hx - ctx.scene.heartPose.swingX - mv.cx;
          const dmy = hy - mv.cy;
          const dmz = s.structure === Structure.LvCavity ? 0 : hz - ctx.scene.heartPose.zAnn;
          const keep = secOrificeKeep(ctx.secShear, dmx * dmx + dmy * dmy + dmz * dmz);
          sigma += sec * keep * SEC_GAIN * secTexture(hx, hy, hz, ctx.secShift, s.structure, latC);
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
        const extraQ = Math.round(Math.max(0, Math.min(1, integrated?.calcium ?? s.extraReflect)) * 255) / 255;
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
      // Thick aortic bosses share the material coordinates of the underlying
      // cusp surface. Resolve through-thickness scatterers before the PSF.
      const offset = s.structure === Structure.AorticValve && heart.anatomy.aorticValve.calcification > 0 &&
        (s.membraneCm ?? 0) > 0 ? s.sdf : 0;
      const mxSc = wall ? wall.m[0] : s.mx + offset * s.nx;
      const mySc = wall ? wall.m[1] : s.my + offset * s.ny;
      const mzSc = wall ? wall.m[2] : s.mz + offset * s.nz;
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
      const grainTissue = tissue === Tissue.Myocardium || tissue === Tissue.Muscle ||
        (tissue === Tissue.Liver && s.structure === Structure.Liver);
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
      if (line && clutterWall > 0 && !seenFluid &&
          (isLaWallM || tissue === Tissue.Pericardium || s.structure === Structure.PericardialFat)) {
        const softRef = Math.max(TRANSMISSION_FLOOR, softTransmission * clutterWall);
        trLineEcho *= retroAtrialGain(transmission, softRef, dhz, r, 0.55);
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
      // Point scatterers use their own strong population instead of the grain lattice (decision 356).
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
        if (integrated) {
          const gain = fg * lk.smooth * latCoh;
          sRe += gain * integrated.re;
          sIm += gain * integrated.im;
        }
      }
      let cm = 0, wallReturn = 0;
      if (clutter > 0) {
        cm = chestWallClutter(ctx, li, r);
        let fraction = 0;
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
          fraction = Math.exp(-(si - lastLvWall) * dr / LV_WALL_CLUTTER_DECAY_CM) * diffuse / cm;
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
          cm *= delayedWallSurvival(r, harm ? 1 : 0, fraction) *
            clutterLoss(transmission, softTransmission, clutterWall) / transmission;
        } else {
          cm *= delayedWallSurvival(r, harm ? 1 : 0, fraction);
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
          const echoRe = sigma * zr + specular + grain, echoIm = sigma * zi;
          re[k * nFrame + idx] = screenRe * echoRe - screenIm * echoIm + (harm ? 0 : ringDown);
          im[k * nFrame + idx] = screenIm * echoRe + screenRe * echoIm;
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
      const loss = pathAttenuationDb(tissue, s.structure, inHeart, ctx.windowAttenuation);
      const attenNp = ATTEN_NP_PER_DB * loss * fAtten * dr
        + (line ? mineralAttenNp(mineralFill * dr, fAtten) : 0);
      if (atten) atten[idx] = attenNp;
      if (cmmTr) {
        // CMM shares the classifier, not the M-mode line's harmonic quadrature or loss.
        const f0 = ctx.scene.physics.frequencyMHz;
        const txNp = ATTEN_NP_PER_DB * loss * f0 * dr;
        txLine *= Math.exp(-(txNp + mineralAttenNp(txFill * dr, f0)));
      }
      if (fundamental) {
        fundamental[idx] = ATTEN_NP_PER_DB * loss * ctx.scene.physics.frequencyMHz * dr;
      }
      if (tissue === Tissue.Fluid) seenFluid = true;
      transmission *= Math.exp(-attenNp);
      if (transmission < TRANSMISSION_FLOOR) transmission = TRANSMISSION_FLOOR;
      softTransmission *= Math.exp(-ATTEN_NP_PER_DB * SOFT_TISSUE_ATTEN_DB * fAtten * dr);
      if (softTransmission < TRANSMISSION_FLOOR) softTransmission = TRANSMISSION_FLOOR;
    }
  }
}
