import { tdiAnchor, tdiOffset } from '@/simulator/doppler/spectral/tdiTracking';
import { SpectralPacketStream } from '@/simulator/doppler/spectral/packetStream';
import {
  TDI_CELLS, TDI_ELEVATION_SPAN, TDI_LATERAL_SPAN, tdiCellSigmaMps, tdiFibreVariance, tdiGateGradient,
} from '@/simulator/doppler/spectral/tdiGate';
import { dot, radToDeg, smoothstep } from '@/core/vec3';
import { heartAnchors, ROOT_EXCURSION, type HeartPose } from '@/simulator/anatomy/heartModel';
import { heartSwingX } from '@/simulator/anatomy/heartPose';
import { sceneClassifier } from '@/simulator/anatomy/sceneClassifier';
import { Structure, Tissue, type TissueSample } from '@/simulator/anatomy/tissue';
import { tvShortening } from '@/simulator/anatomy/valveSkirt';
import { sampleTable } from '@/simulator/cardiac-cycle/cycleModel';
import { annularKinematics } from '@/simulator/cardiac-cycle/materialMotion';
import { respiratoryDepth } from '@/simulator/cardiac-cycle/respiration';
import { PATH_STEP_CM, relativeEchoAmplitude } from '@/simulator/doppler/acousticAccess';
import { ABDOMINAL_LENGTH_CM, abdominalAortaDepthCm } from '@/simulator/doppler/flow-primitives/aorticNetwork';
import { windowFromSkin } from '@/simulator/windows/skinWindow';
import {
  lvotNarrowing,
  sampleFlow,
  sampleTissueVelocity,
  trRegurgitantOrigin,
  type FlowSample,
} from '@/simulator/doppler/flow-primitives/flowField';
import type { TissueMotionCache } from '@/simulator/doppler/flow-primitives/tissueClutterVelocity';
import {
  accumulateContinuousWaveSpectrum,
  accumulatePulsedSpectrum,
} from '@/simulator/doppler/spectral/pulsedIq';
import {
  cwOverlapWeight,
  cwOverlapWidthSq,
  cwProjectedVelocity,
  pulsedCellVolume,
  depthLimitedPulsedAcquisition,
  rayleighBackscatterGain,
  sampleVolumeWeight,
  sliceHalfWidthCm,
} from '@/simulator/doppler/spectral/scatteringModel';
import {
  presentSpectralColumn,
  SPECTRAL_BINS,
  type VelocitySample,
} from '@/simulator/doppler/spectral/spectrum';
import type { SpectralFrameTiming } from '@/simulator/doppler/dopplerPerf';
import { cwMitralJetOccupancy } from '@/simulator/doppler/spectral/mitralJetOccupancy';
import { inMitralPocket, mitralRegurgitantOrigin } from '@/simulator/doppler/flow-primitives/regurgitantJets';
import { valveClickSignal, valveClickWeight } from '@/simulator/doppler/spectral/valveClicks';
import type { BeamFrame } from '@/simulator/probe/pose';
import { clampCursorTheta, clampGateDepth } from '@/simulator/renderer/beamGeometry';
import {
  beamHalfWidthCm,
  elementPhaseK,
  steeringGain,
} from '@/simulator/renderer/acoustic/acoustics';
import { MODALITIES } from '@/simulator/renderer/modality';
import { DUPLEX_BMODE_SHARE } from '@/simulator/renderer/pulseTiming';
import { dopplerSignalPowerGain } from '../acousticOutputModes';
import { CW_RECEIVE_RANGE_CM } from '../acquisitionKeys';
import { resolveAnatomicalMmodeSegment } from '../anatomicalMmode';
import type { PolarFrameSpec } from '@/simulator/renderer/types';
import type { GateInfo } from '../protocol';
import type { StripCtx } from '../stripEngine';

import { gateInSamAcceleration, insideLvot, lvotSectionAt, ventricularBlood } from '@/simulator/doppler/lvotSection';
import { receivedVelocityRange } from './autoScale';
import { CwSite } from './outflowQuality';

// A myocardial return 35 dB above blood (midpoint of the 30–40 dB
// range) keeps annular tones above the receiver knee at reduced drive.
// Cancel this sensitivity on screen, where it would saturate the ridge.
const TDI_TISSUE_POWER = 10 ** 3.5;
const TDI_DISPLAY_POWER = 15.5 / TDI_TISSUE_POWER;

/**
 * Transmit focus of a spectral column (cm). CW focuses at the depth set on its cursor (the click on the CW line, or the
 * auto-aim's target), as a console's steerable CW cursor does and as the output model already assumes
 * (`acousticOutputModes`); it used to take the 2D focus, which CW mode does not show: on the severe AS jet (CW cursor at
 * 12 cm) the column-peak p95 then ran from 0.6 dB with the 2D focus at 3 cm to 7.5 dB at 12 cm; at the cursor depth it
 * is 7.2 dB at any 2D focus, and a click at 4 cm defocuses it to 2.5 dB. PW and TDI keep the 2D focus for now: moving
 * theirs to the gate shifts the auto-measured restrictive mitral DT and low-power TDI e′, which would need retuning.
 */
export function spectralFocusCm(inp: Pick<StripCtx['input'], 'modality' | 'gateDepthCm'>, spec: PolarFrameSpec): number {
  return inp.modality === 'cw' ? clampGateDepth(inp.gateDepthCm, spec.depthCm) : spec.focusCm;
}

/**
 * CW has no range gate: it receives wherever the transmit and receive halves of the beam overlap, whatever depth the 2D
 * image shows. Display depth (max 30 cm) only frames the image, so CW integrates to at least 24 cm; path attenuation
 * handles the loss. Bounded by the display depth, a 10 cm depth used to lose the severe AS jet (visible edge 4.24 ->
 * 1.85 m/s) and the PH TR Vmax (3.72 m/s -> no signal).
 */
export { CW_RECEIVE_RANGE_CM };

export function cwReceiveRangeCm(spec: PolarFrameSpec): number {
  return Math.max(spec.depthCm, CW_RECEIVE_RANGE_CM);
}

/** Below this a half of the beat has no jet to align with: its measurements keep the whole-beat angle. */
export const CW_PHASE_FLOW_MIN_MPS = 0.6;

/** Intrinsic beat variation at a given respiratory depth. Expiration
 * isolates the common drift from the inspiratory augmentation of PA/TR. */
export function spectralBeatFactors(startS: number, respiration: StripCtx['input']['patient']['respiration']) {
  const drift = 0.004 * Math.sin(2.7 * startS) + 0.002 * Math.sin(5.9 * startS);
  const breath = respiration === 'free-breathing' ? respiratoryDepth(startS) : respiration === 'inspiration' ? 1 : 0;
  return { left: 1 + drift, right: (1 + drift) * (1 + 0.03 * breath) };
}

/** Held acquisitions use the reference jet on every beat. Free breathing
 * shares one R-wave clock across fresh columns and cached CW rays. */
export function spectralAcquisitionFactors(
  timeS: number, phase: number, rrS: number, respiration: StripCtx['input']['patient']['respiration'],
) {
  if (respiration !== 'free-breathing') return { left: 1, right: 1 };
  const startS = Math.round((timeS - phase * rrS) * 1000) / 1000;
  return spectralBeatFactors(startS, respiration);
}

export interface GateFlowCache {
  ejection?: GateInfo['pwEjection'];
  key: string;
  best: number;
  bx: number;
  by: number;
  bz: number;
  peakStructure?: number;
  /**
   * Fastest velocity vector of each half of the beat, [speed, vx, vy, vz] (systole, then diastole):
   * CW blood along the line, or TDI wall motion at the gate (s′ in ejection, e′ after mitral opening).
   */
  phaseVec?: [number[], number[]];
  /** CW: peak diastolic mitral-orifice core velocity (m/s) along the cursor ray. */
  cwMitralCoreMps?: number;
}

interface TdiLabel {
  x: number;
  y: number;
  z: number;
  hit: number;
  tissue: Tissue;
  structure: Structure;
}

export type TdiLabelCache = WeakMap<HeartPose, TdiLabel[]>;

/** A chained RR interval has distinct endpoints. Truncate the ±4 ms
 * stencil at the R wave and divide by the actual elapsed time. Keep both
 * off-centre motions local to the column, shared across tissue labels. */
export function tdiAccelerationSampler(phase: number, { rrS, chained }: StripCtx['tables']) {
  const dt = 0.004, step = dt / rrS;
  const pMinus = chained ? Math.max(0, phase - step) : (1 + phase - step) % 1;
  const pPlus = chained ? Math.min(1, phase + step) : (phase + step) % 1;
  const duration = chained ? (pPlus - pMinus) * rrS : 2 * dt;
  const minus: TissueMotionCache = {}, plus: TissueMotionCache = {};
  return (velocity: (p: number, cache: TissueMotionCache) => number) =>
    (velocity(pPlus, plus) - velocity(pMinus, minus)) / duration;
}

export interface SpectralSampleOptions {
  /** Only static scene labels. No power or velocity is cached. */
  tdiLabels?: TdiLabelCache;
  /** Retains the overlapping complex samples of this acquisition only. */
  packets?: SpectralPacketStream;
  /** Optional pre-cached central-ray relative echo amplitude query for this pose and phase bin. */
  received?: (depthCm: number) => number;
  /** Optional reusable scratch buffer for the raw spectral column (SPECTRAL_BINS). */
  outColumn?: Float32Array;
  /** Optional reusable scratch buffer for the presented spectral column (SPECTRAL_BINS). */
  outDisplay?: Float32Array;
  /** Optional hook receiving the un-presented CW raw spectrum and valve-click ray geometry before presentation. */
  onRawCw?: (
    rawColumn: Float32Array,
    clickPoints: readonly number[],
    clickPowers: readonly number[],
    rayHeartDir: { x: number; y: number; z: number },
    origins: Float32Array,
    range: readonly [number, number],
    density: Float32Array,
    exchange: Float32Array,
  ) => void;
  /** Sweep column duration (s) for sub-column valve-click peak integration (0 = point sample). */
  colDtS?: number;
}

/** Sample one spectral Doppler column (PW, CW or TDI) at a given cardiac phase and time instant. */
/** Reused scratch packet stream when callers omit `options.packets` (reset before each use). */
const FALLBACK_PACKETS = new SpectralPacketStream();
function fallbackPackets(): SpectralPacketStream {
  FALLBACK_PACKETS.reset();
  return FALLBACK_PACKETS;
}

export function sampleSpectralColumn(
  beam: BeamFrame,
  spec: PolarFrameSpec,
  phase: number,
  col: number,
  stripHead: number,
  timeS: number,
  ctx: StripCtx,
  flowSample: FlowSample,
  tissueSample: TissueSample,
  timing?: SpectralFrameTiming,
  options?: SpectralSampleOptions,
): {
  column: Float32Array;
  display: Float32Array;
  origins?: Float32Array;
  range: readonly [number, number];
  clickWeight: number;
} {
  const inp = ctx.input;
  const scene = ctx.scene(phase);
  const hf = scene.heart.frame;
  const f0MHz = inp.settings.frequencyMHz;
  const focusCm = spectralFocusCm(inp, spec);
  const isTdi = inp.modality === 'tdi';
  const isCw = inp.modality === 'cw';
  // the console's Doppler power on every echo of the column, not on the receiver noise (decision 361): 1 at full power
  const txPower = dopplerSignalPowerGain(inp);
  // PW keeps only the diastolic filling and AR returns of its gate: an AR jet there contaminates the mitral E/A
  const origins = isCw || inp.modality === 'pw' ? new Float32Array(CwSite.MitralOpenPhase + 1) : undefined;
  const gateLenOrNull = isCw ? null : inp.spectral.gateLengthCm;
  const anchorDepth = clampGateDepth(inp.gateDepthCm, spec.depthCm);
  const backscatterScale = rayleighBackscatterGain(f0MHz, isTdi);
  const theta = clampCursorTheta(inp.cursorThetaRad, spec.sectorRad);
  const ct = Math.cos(theta),
    sn = Math.sin(theta);
  // Phased-array two-way element directivity (matches B-mode & Color Doppler): steered spectral
  // lines lose echo power symmetrically with |theta| and probe frequency.
  const steerK = elementPhaseK(f0MHz);
  const steerG = steeringGain(Math.fround(sn), steerK, steerK);
  const steerPow = steerG * steerG;
  const dx = beam.forward.x * ct + beam.lateral.x * sn;
  const dy = beam.forward.y * ct + beam.lateral.y * sn;
  const dz = beam.forward.z * ct + beam.lateral.z * sn;
  const anchor = isTdi && !scene.testHeartClassifier
    ? tdiAnchor(scene.heart, ctx.tables, beam.origin, { x: dx, y: dy, z: dz }, anchorDepth)
    : undefined;
  // The ED reference sets the pulsed PRF for the entire beat. Only the
  // instantaneous receive range and its sampled volume move with tissue.
  const gateDepthCm = anchor
    ? clampGateDepth(anchorDepth + tdiOffset(anchor, scene.heartPose), spec.depthCm) : anchorDepth;
  const dhx = dx * hf.ex.x + dy * hf.ex.y + dz * hf.ex.z;
  const dhy = dx * hf.ey.x + dy * hf.ey.y + dz * hf.ey.z;
  const dhz = dx * hf.ez.x + dy * hf.ez.y + dz * hf.ez.z;
  const diastole = origins && phase >= ctx.tables.timings.ejectionEndS / ctx.tables.rrS
    ? { dx: dhx, dy: dhy, dz: dhz, mitral: 0, aorticRegurgitation: 0 }
    : undefined;
  if (origins) origins[CwSite.MitralOpenPhase] = ctx.tables.timings.mitralOpenS / ctx.tables.rrS;
  const hp = scene.heartPose;
  const av = ctx.flow.avCenter;
  const axis = ctx.flow.avAxis;
  const valveX = av.x + hp.swingX;
  const valveZ = av.z + hp.zAnn * ROOT_EXCURSION;
  const trOrigin = trRegurgitantOrigin(ctx.flow, hp);
  const { ejectionStartS, ejectionEndS } = ctx.tables.timings;
  const obstruction = ctx.flow.lvotObstruction;
  const samLoss = isCw && obstruction?.dynamic
    ? lvotNarrowing(obstruction.fMax, true,
      (phase * ctx.tables.rrS - ejectionStartS) / (ejectionEndS - ejectionStartS))
    : 0;
  const beat = spectralAcquisitionFactors(timeS, phase, ctx.tables.rrS, inp.patient.respiration);
  const trFraction = isCw && ctx.flow.trVmaxMps && ctx.flow.enabled['tr-jet'] !== false
    ? sampleTable(ctx.tables.trVelocityMps, phase) / ctx.flow.trVmaxMps : 0;
  const trActive = trFraction > 0.02;
  const trCoreRadiusSq = ctx.flow.trEroCm2 ? ctx.flow.trEroCm2 / Math.PI : 0.16 ** 2;
  // The proximal TR neck follows -z. Use its common angle for the
  // aperture, not the directions of individual entrained scatterers.
  const trSinSq = Math.max(0, 1 - dhz * dhz);
  const crossing = trActive && ctx.flow.trEroCm2 ? smoothstep(0.045, 0.09, trSinSq) : 0;
  const functionalArea = isCw && ctx.flow.enabled['mr-jet'] !== false &&
      ctx.caseDef.hemodynamics.regurgitation.mr?.timing === 'functional'
    ? hp.state.mrEffectiveAreaCm2 ?? 0 : 0;
  const mrOrigin = functionalArea > 0 ? mitralRegurgitantOrigin(ctx.flow, hp) : undefined;
  const mrSpeed = mrOrigin ? sampleTable(ctx.tables.mrVelocityMps, phase) : 0;
  const classifyScene = sceneClassifier(scene, { skipNormals: true });
  const lx = beam.lateral.x * ct - beam.forward.x * sn,
    ly = beam.lateral.y * ct - beam.forward.y * sn,
    lz = beam.lateral.z * ct - beam.forward.z * sn;
  const lhx = lx * hf.ex.x + ly * hf.ex.y + lz * hf.ex.z;
  const lhy = lx * hf.ey.x + ly * hf.ey.y + lz * hf.ey.z;
  const lhz = lx * hf.ez.x + ly * hf.ez.y + lz * hf.ez.z;
  const nhx = beam.normal.x * hf.ex.x + beam.normal.y * hf.ex.y + beam.normal.z * hf.ex.z;
  const nhy = beam.normal.x * hf.ey.x + beam.normal.y * hf.ey.y + beam.normal.z * hf.ey.z;
  const nhz = beam.normal.x * hf.ez.x + beam.normal.y * hf.ez.y + beam.normal.z * hf.ez.z;
  const tAcoustic = timing ? performance.now() : 0;
  const received =
    options?.received ??
    relativeEchoAmplitude(
      scene,
      beam.origin,
      { x: dx, y: dy, z: dz },
      beam.contact,
      PATH_STEP_CM,
      scene.physics.frequencyMHz,
      isCw,
      { x: lx, y: ly, z: lz },
      focusCm,
    );
  if (timing) timing.acousticAccessMs += performance.now() - tAcoustic;
  const samples: VelocitySample[] = [];
  let pulmonaryPeak = 0;
  const aliasing = MODALITIES[inp.modality].aliasing;

  // The same HeartPoseBinCache entry can serve several columns. Reuse only
  // the tissue label at the exact same point in an otherwise static scene.
  // The Doppler field is still evaluated at each column's continuous phase.
  const memo = !isCw && !inp.spectral.hprf && !scene.testHeartClassifier &&
    inp.patient.respiration !== 'free-breathing' ? options?.tdiLabels : undefined;
  let labels = memo?.get(hp);
  if (memo && !labels) {
    labels = [];
    memo.set(hp, labels);
  }
  let labelIndex = 0;

  // Estimate axial blood acceleration (dv/dt) at the PW gate center for intra-packet chirp physics.
  // Over ±4 ms cardiac geometry moves <0.4 mm, so reusing the column's already-computed HeartPose
  // while querying beat flow tables at pPrev/pNext preserves dv/dt without two redundant pose builds.
  let gateAccelMps2 = 0;
  let gateReverses = false;
  const tAccel = timing && aliasing ? performance.now() : 0;
  if (aliasing && !isTdi) {
    const dtAcc = 0.004;
    const dPhase = dtAcc / ctx.tables.rrS;
    const pPrev = (((phase - dPhase) % 1) + 1) % 1;
    const pNext = (((phase + dPhase) % 1) + 1) % 1;
    const r0 = gateDepthCm;
    const px0 = beam.origin.x + dx * r0;
    const py0 = beam.origin.y + dy * r0;
    const pz0 = beam.origin.z + dz * r0;
    const hx0 =
      (px0 - hf.origin.x) * hf.ex.x + (py0 - hf.origin.y) * hf.ex.y + (pz0 - hf.origin.z) * hf.ex.z;
    const hy0 =
      (px0 - hf.origin.x) * hf.ey.x + (py0 - hf.origin.y) * hf.ey.y + (pz0 - hf.origin.z) * hf.ey.z;
    const hz0 =
      (px0 - hf.origin.x) * hf.ez.x + (py0 - hf.origin.y) * hf.ez.y + (pz0 - hf.origin.z) * hf.ez.z;
    const gEntry = labels?.[labelIndex];
    const gCached = gEntry && gEntry.x === px0 && gEntry.y === py0 && gEntry.z === pz0 ? gEntry : undefined;
    const gateCls = gCached?.hit ?? classifyScene(px0, py0, pz0, tissueSample);
    if (gCached) {
      tissueSample.tissue = gCached.tissue;
      tissueSample.structure = gCached.structure;
    }
    if (labels) {
      if (!gCached) {
        labels[labelIndex] = {
          x: px0, y: py0, z: pz0, hit: gateCls, tissue: tissueSample.tissue, structure: tissueSample.structure,
        };
      }
      labelIndex++;
    }
    const gateStructure =
      gateCls !== 0 && tissueSample.tissue === Tissue.Blood ? tissueSample.structure : undefined;
    sampleFlow(ctx.flow, ctx.tables, hp, pPrev, hx0, hy0, hz0, flowSample, gateStructure, diastole);
    const vPrev = flowSample.present
      ? -(flowSample.vx * dhx + flowSample.vy * dhy + flowSample.vz * dhz)
      : 0;
    sampleFlow(ctx.flow, ctx.tables, hp, pNext, hx0, hy0, hz0, flowSample, gateStructure, diastole);
    const vNext = flowSample.present
      ? -(flowSample.vx * dhx + flowSample.vy * dhy + flowSample.vz * dhz)
      : 0;
    gateAccelMps2 = Math.max(-25, Math.min(25, (vNext - vPrev) / (2 * dtAcc)));
    gateReverses = vPrev * vNext < 0;
    if (timing) timing.accelChirpMs += performance.now() - tAccel;
  }

  // The gate can straddle moving walls or pass through blood.
  // Linearize each intercepted tissue independently at the gate centre.
  let tissueMass = 0;
  const tdi = isTdi ? {
    acceleration: tdiAccelerationSampler(phase, ctx.tables),
    shearEnergy: 0,
    rates: new Map<number, { gradient: ReturnType<typeof tdiGateGradient>; acceleration: number }>(),
  } : null;
  const classify = (
    r: number,
    dr: number,
    du: number,
    dv: number,
    tapNorm: number,
    isPrimaryGate = true,
    cell?: (typeof TDI_CELLS)[number],
    gDepth = gateDepthCm,
  ): number => {
    const px = beam.origin.x + dx * r + lx * du + beam.normal.x * dv;
    const py = beam.origin.y + dy * r + ly * du + beam.normal.y * dv;
    const pz = beam.origin.z + dz * r + lz * du + beam.normal.z * dv;
    const hx =
      (px - hf.origin.x) * hf.ex.x + (py - hf.origin.y) * hf.ex.y + (pz - hf.origin.z) * hf.ex.z;
    const hy =
      (px - hf.origin.x) * hf.ey.x + (py - hf.origin.y) * hf.ey.y + (pz - hf.origin.z) * hf.ey.z;
    const hz =
      (px - hf.origin.x) * hf.ez.x + (py - hf.origin.y) * hf.ez.y + (pz - hf.origin.z) * hf.ez.z;
    const entry = labels?.[labelIndex];
    const cached = entry && entry.x === px && entry.y === py && entry.z === pz ? entry : undefined;
    const cls = cached?.hit ?? classifyScene(px, py, pz, tissueSample);
    if (cached) {
      tissueSample.tissue = cached.tissue;
      tissueSample.structure = cached.structure;
    }
    if (labels) {
      if (!cached) {
        labels[labelIndex] = {
          x: px, y: py, z: pz, hit: cls, tissue: tissueSample.tissue, structure: tissueSample.structure,
        };
      }
      labelIndex++;
    }
    const inScene = cls !== 0;
    const beamWeight =
      (isCw ? cwOverlapWeight(r, focusCm, du, dv) : sampleVolumeWeight(r, focusCm, dr, du, dv, gateLenOrNull)) *
      backscatterScale *
      steerPow *
      tapNorm;
    if (cell && tdi) {
      if (inScene && (cached?.tissue ?? tissueSample.tissue) === Tissue.Myocardium) {
        const power = received(r) ** 2 * beamWeight * TDI_TISSUE_POWER;
        if (power <= 0) return cls;
        const structure = cached?.structure ?? tissueSample.structure;
        const tv = sampleTissueVelocity(ctx.heart, ctx.tables, phase, hx, hy, hz, structure, hp.swingX);
        const axial = tv.vx * dhx + tv.vy * dhy + tv.vz * dhz;
        const vPerp = Math.sqrt(
          Math.max(0, tv.vx * tv.vx + tv.vy * tv.vy + tv.vz * tv.vz - axial * axial),
        );
        tissueMass += power;
        let rates = tdi.rates.get(structure);
        if (!rates) {
          // A shallow tap can be clamped to 0.25 cm. Undo its actual
          // offset from the gate centre, retaining dr for the beam kernel.
          const offset = r - gDepth;
          const at = (a: number, u: number, w: number, ph = phase, cache?: TissueMotionCache) => {
            const tv = sampleTissueVelocity(
              ctx.heart, ctx.tables, ph,
              hx + dhx * (a - offset) + lhx * (u - du) + nhx * (w - dv),
              hy + dhy * (a - offset) + lhy * (u - du) + nhy * (w - dv),
              hz + dhz * (a - offset) + lhz * (u - du) + nhz * (w - dv),
              structure, hp.swingX, cache,
            );
            return -(tv.vx * dhx + tv.vy * dhy + tv.vz * dhz);
          };
          rates = {
            gradient: tdiGateGradient(
              at, inp.spectral.gateLengthCm, beamHalfWidthCm(gDepth, focusCm), sliceHalfWidthCm(gDepth),
            ),
            acceleration: tdi.acceleration((p, cache) => at(0, 0, 0, p, cache)),
          };
          tdi.rates.set(structure, rates);
        }
        // The less coherent fibres in a myocardial gate shorten at
        // different rates, with additional transverse motion and a small
        // spread in activation time. Average their variance over the gate.
        tdi.shearEnergy += power * tdiFibreVariance(axial, vPerp, rates.acceleration, inp.spectral.gateLengthCm);
        samples.push({
          v: -axial,
          weight: power,
          dispersion: 0,
          tissueSigmaMps: tdiCellSigmaMps(cell, rates.gradient),
          vPerp,
          depthCm: r,
          focusCm,
          gateLengthCm: gateLenOrNull,
          frequencyMHz: f0MHz,
          accelMps2: rates.acceleration,
        });
      }
      return cls;
    }
    if (!inScene) return cls;
    if (tissueSample.tissue === Tissue.Myocardium || tissueSample.tissue === Tissue.Valve) {
      // Myocardial/valve wall-thump clutter. In PW a myocardial echo moves at its true axial velocity, as in colour,
      // CMM and TDI, so the wall filter removes it only when set above the wall's speed. normal-excellent PW gate on the
      // lateral annulus (10.35 cm), 12-20 cm/s band p95: −3.6 dB at the default 8 cm/s, −16.3 at 15, gone at 25 (it was
      // capped under ±5.8 cm/s, so −30 dB at any WF ≥ 8). Mitral/LVOT/RVOT auto-measures are unchanged. CW and valve
      // leaflets keep the tanh cap: the default CW (20 cm/s) and PW filters suppress them, and lowering the filter lets
      // them break through near the baseline.
      const clutterPower = received(r) ** 2 * beamWeight * (isCw ? 0.42 : 3.2);
      if (clutterPower > 0) {
        const tv = sampleTissueVelocity(
          ctx.heart,
          ctx.tables,
          phase,
          hx,
          hy,
          hz,
          tissueSample.structure,
          hp.swingX,
        );
        const axial = tv.vx * dhx + tv.vy * dhy + tv.vz * dhz;
        const vCap = isCw ? 0.078 : 0.058;
        const vClutter =
          !isCw && tissueSample.tissue === Tissue.Myocardium
            ? -axial
            : Math.tanh(-axial / (vCap * 1.15)) * vCap;
        samples.push({
          v: vClutter,
          weight: clutterPower,
          dispersion: 0.04,
          depthCm: r,
          focusCm,
          gateLengthCm: gateLenOrNull,
          frequencyMHz: f0MHz,
        });
      }
      return cls;
    }
    if (tissueSample.tissue !== Tissue.Blood) return cls;
    const power = received(r) ** 2 * beamWeight;
    if (power <= 0) return cls;
    sampleFlow(ctx.flow, ctx.tables, hp, phase, hx, hy, hz, flowSample, tissueSample.structure, diastole);
    if (!flowSample.present) {
      samples.push({ v: 0, weight: 0.3 * power, dispersion: 0.05, depthCm: r });
      return cls;
    }
    const projected = flowSample.vx * dhx + flowSample.vy * dhy + flowSample.vz * dhz;
    const axialSample = isCw ? cwProjectedVelocity(
      r, du, dv, projected,
      flowSample.vx * lhx + flowSample.vy * lhy + flowSample.vz * lhz,
      flowSample.vx * nhx + flowSample.vy * nhy + flowSample.vz * nhz,
    ) : projected;
    const speedSq = flowSample.vx * flowSample.vx + flowSample.vy * flowSample.vy + flowSample.vz * flowSample.vz;
    const st = tissueSample.structure;
    const pulmonary = st === Structure.PulmonaryArtery || st === Structure.Rvot;
    const tr = trActive && flowSample.vz < 0 && (st === Structure.RaCavity ||
      (st === Structure.RvCavity && Math.abs(hz - trOrigin.z) < 1.2 &&
        Math.hypot(hx - trOrigin.x - hp.swingX, hy - trOrigin.y) < 0.8));
    let factor = pulmonary || tr ? beat.right : beat.left;
    // At low transvalvular pressure the converging neck occupies less
    // of the receive aperture. The slower shoulders are more apparent
    // with oblique insonation. The central jet retains its peak velocity.
    const obliquity = tr ? 1 - Math.min(1, axialSample ** 2 / Math.max(1e-8, speedSq)) : 0;
    if (tr) factor *= 1 - (0.14 + 0.4 * obliquity + 0.32 * crossing) *
      (1 - smoothstep(0.40, 0.99, trFraction)) - 0.012 * crossing;
    // A tethered slit is narrower than a spatial tap along its short
    // axis. Average the unresolved margins into the received velocity
    // (up to a 15% deficit at vanishing fill), leaving the flow field
    // and the fully resolved velocity unchanged.
    const centreFactor = factor;
    let slitPower = 1, coreShare = 0;
    if (mrOrigin && flowSample.vz < 0 && (st === Structure.LaCavity ||
        (st === Structure.LvCavity && inMitralPocket(hp, hx - hp.swingX - mrOrigin.x, hy - mrOrigin.y, hz - mrOrigin.z)))) {
      const footprint = Math.PI * Math.sqrt(cwOverlapWidthSq(r, focusCm)) * sliceHalfWidthCm(r);
      const missed = smoothstep(0.7, 1.8, -flowSample.vz) * footprint / (functionalArea + footprint);
      factor *= 1 - 0.15 * missed;
      // The coherent core requires overlap on both transmit and receive
      // (power ∝ squared amplitude). Mixed blood contributes over the
      // whole illuminated fraction.
      const fill = 1 - missed;
      const core = smoothstep(0.74, 0.96, -flowSample.vz / Math.max(0.1, mrSpeed));
      slitPower = fill * (1 - core * (1 - fill ** 3));
      // Retain the narrow, undiluted vena-contracta return at its own
      // Doppler frequency. A single averaged speed underestimates VTI.
      // Model 2.4% of the scatterers in the fast core at full recruitment.
      coreShare = 0.024 * core;
    }
    // During opening the outer mitral convergence field extends into
    // the subaortic gate before the return vortex is established. Across
    // the anterior leaflet only slow washout is present. Keep the filling
    // core and any true AR jet, even in a gate straddling the two streams.
    if (!isCw && diastole && st === Structure.Lvot && !diastole.mitral && !diastole.aorticRegurgitation)
      factor /= Math.sqrt(1 + speedSq / 0.023 ** 2);
    const axial = axialSample * factor;
    const normSq = speedSq * factor * factor;
    if (origins && (isCw || isPrimaryGate)) {
      if (diastole && power > 1e-5) {
        const mv = diastole.mitral, ar = diastole.aorticRegurgitation;
        const mi = CwSite.Mitral + (mv >= 0 ? 1 : 0);
        const ai = CwSite.AorticRegurgitation + (ar >= 0 ? 1 : 0);
        origins[mi] = Math.max(origins[mi]!, Math.abs(mv));
        origins[ai] = Math.max(origins[ai]!, Math.abs(ar));
      }
    }
    let occupancy = isCw ? cwMitralJetOccupancy(ctx.flow, hp, tissueSample.structure, hz, flowSample, r, focusCm) : 1;
    // A sub-resolution eccentric neck also occupies only part of the
    // overlapping transmit and receive apertures of the CW image.
    let cwPowerFactor = occupancy * occupancy * slitPower;
    if (origins && isCw) {
      // The lateral taps move apart with defocus. Account for the
      // reduced power per unit width in the split receive aperture.
      const footprintRatio = cwOverlapWidthSq(focusCm, focusCm) / cwOverlapWidthSq(r, focusCm);
      cwPowerFactor *= Math.sqrt(footprintRatio);
      if (tr) {
        cwPowerFactor /= 1 + 4 * obliquity;
        // An oblique core crosses the receive lobe within one look.
        // Its fastest echoes lose coherence before the slower margins.
        const driftSq = normSq * trSinSq * 0.4 ** 2; // cm² over 4 ms
        cwPowerFactor *= Math.exp(-crossing * 1.8 * driftSq / trCoreRadiusSq);
      }
      // The remaining SAM throat area limits the volume backscattering
      // at high speed. Preserve the broad, slow upstream outflow.
      if (samLoss > 0 && axial > 0 && (st === Structure.Lvot || st === Structure.AorticRoot))
        cwPowerFactor *= 1 - samLoss * smoothstep(0.8, 2, axial);
      // In diastole only the fraction of the pencil occupied by the
      // regurgitant neck returns fast flow. The angle to the jet and the
      // split-aperture width at each depth differ between A3C and A5C.
      if (ctx.flow.arEroCm2 > 0 && diastole && Math.abs(diastole.aorticRegurgitation) > 0) {
        const footprint = Math.PI * Math.sqrt(cwOverlapWidthSq(r, focusCm)) * sliceHalfWidthCm(r);
        const aligned = Math.abs(axial) / Math.max(1e-6, Math.sqrt(normSq));
        const share = ctx.flow.arEroCm2 / (ctx.flow.arEroCm2 + footprint);
        const jetShare = 1 - smoothstep(0, 0.45, Math.abs(diastole.aorticRegurgitation)) *
          (1 - share * aligned * aligned);
        occupancy *= jetShare;
        cwPowerFactor *= Math.sqrt(jetShare);
      }
      let site: CwSite | undefined;
      if (st === Structure.AorticRoot || st === Structure.AscendingAorta) site = CwSite.Aorta;
      else if (st === Structure.LaCavity || st === Structure.LaAppendage) site = CwSite.LeftAtrium;
      else if (st === Structure.Lvot) {
        const upstream = (hx - valveX) * axis.x + (hy - av.y) * axis.y + (hz - valveZ) * axis.z;
        if (upstream <= -0.35 && upstream >= -1.8)
          site = CwSite.Proximal;
        // In valvular stenosis a fully occupied proximal lumen and a
        // contracted distal neck contribute distinct coherent populations.
        if (site === CwSite.Proximal && axial > 0 && ctx.flow.avAreaCm2 < ctx.flow.lvotAreaCm2) {
          const bulk = sampleTable(ctx.tables.aorticFlowMlps, phase) / (100 * ctx.flow.lvotAreaCm2);
          const coherence = smoothstep(0.72, 0.94, axial / Math.max(bulk, 0.01));
          // Bound each aperture's relative overlap by the sampled lumen.
          const overlap = Math.min(4, ctx.flow.lvotAreaCm2 / ctx.flow.avAreaCm2);
          cwPowerFactor *= 1 + coherence * (overlap * overlap - 1);
        }
      }
      if (site !== undefined) {
        const index = site + (axial >= 0 ? 0 : 1);
        origins[index] = Math.max(origins[index]!, Math.abs(axial));
        if (site === CwSite.Proximal && axial * axial >= 0.88302222 * normSq) {
          const aligned = CwSite.AlignedLvot + (axial >= 0 ? 0 : 1);
          origins[aligned] = Math.max(origins[aligned]!, Math.abs(axial));
        }
      }
      if (st === Structure.RaCavity && flowSample.vz < 0) {
        const intoAtrium = trOrigin.z - hz;
        // The resolved plume includes entrained atrial blood. Its coherent
        // moving fraction is limited by neck area / Gaussian beam area.
        if (trActive && intoAtrium >= 0 && intoAtrium < (ctx.flow.trEroCm2 ? 5 : 1.6)) {
          const beamAreaOverPi = 0.5 * Math.sqrt(cwOverlapWidthSq(r, focusCm)) * sliceHalfWidthCm(r);
          // Same half-speed neck as the TR field (trace starts at 1.1 r).
          const halfRadius = 0.84 * (ctx.flow.trEroCm2 ? 1 : 1.1);
          occupancy = Math.min(1, halfRadius ** 2 * trCoreRadiusSq / beamAreaOverPi);
        }
        const rx = hx - trOrigin.x - hp.swingX;
        const ry = hy - trOrigin.y;
        const maxAtrialReach = 1.25 + Math.max(0, trOrigin.z - trOrigin.annZ - 0.3);
        // Attribute the return to the resolved neck on the atrial side, before jet expansion.
        if (intoAtrium >= 0 && intoAtrium <= maxAtrialReach && rx * rx + ry * ry <= trCoreRadiusSq && power > 1e-5) {
          const sign = axial >= 0 ? 0 : 1;
          const speed = Math.abs(axial);
          origins[CwSite.Tricuspid + sign] = Math.max(origins[CwSite.Tricuspid + sign]!, speed);
          if (speed * speed >= 0.88302222 * normSq) { // cos²(20°)
            origins[CwSite.AlignedTricuspid + sign] = Math.max(origins[CwSite.AlignedTricuspid + sign]!, speed);
          }
        }
      }
    }
    const vPerp = Math.sqrt(Math.max(0, normSq - axial * axial));
    // Resolve the slower blood entrained at the leaflet tips as the
    // filling column decelerates. The scatterers stay inside the PW band.
    const inflow = !isCw && diastole && Math.abs(diastole.mitral) > 0.05;
    if (coreShare > 0) {
      // Partition the same backscatter between the shear layer and the
      // narrow core. Half-amplitude overlap gives a quarter of its power.
      samples.push({
        v: -axialSample * centreFactor,
        weight: power * occupancy * coreShare,
        cwPowerFactor: 0.25 * cwPowerFactor,
        mixingWidthMps: flowSample.mixingWidthMps,
        dispersion: flowSample.dispersion,
        vPerp: Math.sqrt(Math.max(0, speedSq - axialSample ** 2)) * centreFactor,
        depthCm: r, focusCm, gateLengthCm: null, frequencyMHz: f0MHz,
      });
    }
    samples.push({
      v: -axial,
      weight: power * occupancy * (1 - coreShare),
      cwPowerFactor,
      mixingWidthMps: flowSample.mixingWidthMps,
      dispersion: inflow ? Math.max(flowSample.dispersion,
        0.095 + 0.035 * smoothstep(0, 6, -gateAccelMps2)) : flowSample.dispersion,
      vPerp,
      depthCm: r,
      focusCm,
      gateLengthCm: gateLenOrNull,
      frequencyMHz: f0MHz,
      accelMps2: aliasing && !isTdi && isPrimaryGate ? gateAccelMps2 * factor : undefined,
      unidirectional: aliasing && !isTdi && !gateReverses,
    });
    if (pulmonary && !isCw && isPrimaryGate && flowSample.dispersion > 0.18) {
      pulmonaryPeak = Math.max(pulmonaryPeak, Math.abs(axial));
    }
    return cls;
  };

  // Heart-frame points where the sample volume can meet a valve's leaflets: along the CW line, or the PW gate
  const clickPoints: number[] = [];
  const clickPowers: number[] = [];
  const clickPoint = (r: number): void => {
    const px = beam.origin.x + dx * r,
      py = beam.origin.y + dy * r,
      pz = beam.origin.z + dz * r;
    const point = [
      (px - hf.origin.x) * hf.ex.x + (py - hf.origin.y) * hf.ex.y + (pz - hf.origin.z) * hf.ex.z,
      (px - hf.origin.x) * hf.ey.x + (py - hf.origin.y) * hf.ey.y + (pz - hf.origin.z) * hf.ey.z,
      (px - hf.origin.x) * hf.ez.x + (py - hf.origin.y) * hf.ez.y + (pz - hf.origin.z) * hf.ez.z,
    ];
    // When populating the 1/192 CW phase-bin cache (`onRawCw`), widen the pre-filter by the full ±6 ms
    // column-span cap plus one full phase-bin width (`rrS / 192`) so cached `clickPoints` retain every valve
    // point reachable from any shifted phase or slower sweep / narrower viewport within that bin; the final
    // click weight (line 650) and cache hits always evaluate with exact `colDtS` and `extraSlackS = 0`.
    const cachingCw = isCw && Boolean(options?.onRawCw);
    const preFilterDtS = cachingCw ? 0.012 : (options?.colDtS ?? 0);
    const preFilterSlackS = cachingCw ? ctx.tables.rrS / 192 : 0;
    if (
      valveClickWeight(ctx.heart, hp, ctx.tables, phase * ctx.tables.rrS, point, undefined, preFilterDtS, preFilterSlackS) === 0 ||
      received(r) === 0
    )
      return;
    clickPoints.push(...point);
    clickPowers.push(received(r) ** 2 * steerPow);
  };

  const hprfEnabled = inp.modality === 'pw' && Boolean(inp.spectral.hprf);
  const pulsedAcq = aliasing
    ? depthLimitedPulsedAcquisition(
        anchorDepth,
        inp.spectral.gateLengthCm,
        f0MHz,
        inp.spectral.scaleMps,
        1 - DUPLEX_BMODE_SHARE,
        hprfEnabled,
      )
    : null;

  let primarySampleCount = -1;
  const tQuad = timing ? performance.now() : 0;
  if (isCw) {
    // CW integrates along the entire focused beam, not bounded by the display depth
    // (`cwReceiveRangeCm`), using deterministic 0.18 cm midpoint axial stations (scaled by
    // `drStep / 0.24` to conserve depth-integrated CW power) and 5-tap 3D cross-beam quadrature
    // so narrow vena contractas (AS, MR, AR, HOCM SAM) resolve smoothly with zero barcode jitter.
    const drStep = 0.18;
    const drScale = drStep / 0.24;
    const rJitter = 0.5 * drStep;
    const cwRangeCm = cwReceiveRangeCm(spec);
    for (let r = 1.0 + rJitter; r < cwRangeCm; r += drStep) {
      if (received(r) === 0) break;
      const wl = Math.sqrt(cwOverlapWidthSq(r, focusCm));
      const we = sliceHalfWidthCm(r);
      const centerCls = classify(r, 0, 0, 0, 0.4 * drScale);
      if (centerCls === 2) {
        classify(r, 0, -0.55 * wl, 0, 0.16 * drScale);
        classify(r, 0, 0.55 * wl, 0, 0.16 * drScale);
        classify(r, 0, 0, -0.5 * we, 0.14 * drScale);
        classify(r, 0, 0, 0.5 * we, 0.14 * drScale);
        clickPoint(r);
      } else if (
        centerCls === 1 &&
        (tissueSample.tissue === Tissue.Blood ||
          tissueSample.structure === Structure.DescendingAorta ||
          tissueSample.structure === Structure.PosteriorMediastinum ||
          tissueSample.structure === Structure.SuperiorMediastinum ||
          tissueSample.structure === Structure.PericardialFat ||
          tissueSample.structure === Structure.Diaphragm ||
          (tissueSample.structure === Structure.ChestWall &&
            tissueSample.sdf > -Math.max(0.55 * wl, 0.5 * we) - 0.1))
      ) {
        classify(r, 0, -0.55 * wl, 0, 0.16 * drScale);
        classify(r, 0, 0.55 * wl, 0, 0.16 * drScale);
        classify(r, 0, 0, -0.5 * we, 0.14 * drScale);
        classify(r, 0, 0, 0.5 * we, 0.14 * drScale);
      }
    }
  } else {
    const g = inp.spectral.gateLengthCm;
    const gateDepths =
      pulsedAcq && pulsedAcq.ghostDepthsCm.length > 0
        ? [gateDepthCm, ...pulsedAcq.ghostDepthsCm]
        : [gateDepthCm];
    // Deterministic stratified 3D sample-volume quadrature (4 axial x 3 lateral x 2 elevation = 24 taps)
    // with static low-discrepancy intra-cell stagger (constant across columns so adjacent 4 ms columns
    // never suffer random tap-jitter vertical barcode striping).
    const nAx = 4;
    const nLat = 3;
    const nEl = 2;
    const invN = 1 / (nAx * nLat * nEl);
    const gateWiden = smoothstep(0.4, 1.0, g);
    const latSpan = 1.15 + 0.85 * gateWiden;
    const elSpan = 1.05 + 0.75 * gateWiden;
    for (let gi = 0; gi < gateDepths.length; gi++) {
      const gDepth = gateDepths[gi]!;
      const isPrimary = gi === 0;
      if (inp.modality === 'pw') for (const k of [-0.5, 0, 0.5]) clickPoint(gDepth + k * g);
      if (tdi) {
        tdi.rates.clear();
        for (const cell of TDI_CELLS) {
          const dr = cell.r.mean * g;
          const r = Math.max(0.25, gDepth + dr);
          classify(r, dr, cell.u.mean * beamHalfWidthCm(r, focusCm),
            cell.v.mean * sliceHalfWidthCm(r), cell.weight, isPrimary, cell, gDepth);
        }
      } else for (let ia = 0; ia < nAx; ia++) {
        for (let il = 0; il < nLat; il++) {
          for (let ie = 0; ie < nEl; ie++) {
            const jAx = (il * 2 + ie + 0.5) / (nLat * nEl);
            const jLat = (ia * 2 + ie + 0.5) / (nAx * nEl);
            const jEl = (ia * 3 + il + 0.5) / (nAx * nLat);
            const dr = ((ia + 0.06 + 0.88 * jAx) / nAx - 0.5) * 1.4 * g;
            const r = Math.max(0.25, gDepth + dr);
            const wl = beamHalfWidthCm(r, focusCm);
            const we = sliceHalfWidthCm(r);
            const du = ((il + 0.06 + 0.88 * jLat) / nLat - 0.5) * latSpan * wl;
            const dv = ((ie + 0.06 + 0.88 * jEl) / nEl - 0.5) * elSpan * we;
            const volume = pulsedCellVolume(r, focusCm, g, latSpan, elSpan);
            classify(r, dr, du, dv, invN * volume, isPrimary);
          }
        }
      }
      if (isPrimary && gateDepths.length > 1) primarySampleCount = samples.length;
    }
  }
  if (timing) {
    timing.quadratureMs += performance.now() - tQuad;
    timing.samplesEvaluated += samples.length;
    timing.columns += 1;
  }

  const rangeSamples = primarySampleCount >= 0 ? samples.slice(0, primarySampleCount) : samples;
  const range = receivedVelocityRange(rangeSamples, inp.modality === 'pw');
  const column = options?.outColumn ?? new Float32Array(SPECTRAL_BINS);
  const display = options?.outDisplay ?? new Float32Array(SPECTRAL_BINS);
  const tClicks = timing ? performance.now() : 0;
  const clickSig = clickPoints.length
    ? valveClickSignal(
        ctx.heart,
        hp,
        ctx.tables,
        phase * ctx.tables.rrS,
        clickPoints,
        { x: dhx, y: dhy, z: dhz },
        clickPowers,
        options?.colDtS ?? 0,
      )
    : { weight: 0, instantWeight: 0, cwDisplayWeight: 0, direction: 0, pwSpreadMps: 0 };
  if (timing) timing.valveClicksMs += performance.now() - tClicks;

  if (aliasing) {
    const effectiveScaleMps = pulsedAcq!.effectiveScaleMps;
    const maxShift = 0.85 * Math.max(0.01, effectiveScaleMps);
    const clampedShift = Math.max(-maxShift, Math.min(maxShift, inp.spectral.baselineShiftMps));
    const effectiveSpectral =
      effectiveScaleMps < inp.spectral.scaleMps || clampedShift !== inp.spectral.baselineShiftMps
        ? { ...inp.spectral, scaleMps: effectiveScaleMps, baselineShiftMps: clampedShift }
        : inp.spectral;
    const tSynth = timing ? performance.now() : 0;
    accumulatePulsedSpectrum(
      samples,
      effectiveSpectral,
      f0MHz,
      ctx.caseDef.seed,
      timeS,
      column,
      anchorDepth,
      focusCm,
      isTdi,
      tdi && tissueMass > 0 ? Math.sqrt(tdi.shearEnergy / tissueMass) : 0,
    );
    if (timing) timing.spectrumSynthMs += performance.now() - tSynth;
    const tPres = timing ? performance.now() : 0;
    const packets = options?.packets ?? fallbackPackets();
    const acquisition = isTdi
      ? {
          measured: packets.measure(column, 'tdi', effectiveSpectral, f0MHz, timeS, ctx.caseDef.seed, 2),
          tdiGateVolume: pulsedCellVolume(gateDepthCm, focusCm, inp.spectral.gateLengthCm,
            TDI_LATERAL_SPAN, TDI_ELEVATION_SPAN),
        }
      : packets.acquirePw(column, effectiveSpectral, f0MHz, timeS, ctx.caseDef.seed, pulmonaryPeak);
    // the display calibration of the mode stays apart from the power: presentSpectralColumn applies txPower once, to the
    // column the screen and the envelope both read, and to its click and diffuse backscatter
    presentSpectralColumn(
      column,
      effectiveSpectral,
      stripHead,
      ctx.caseDef.seed,
      f0MHz,
      1 - DUPLEX_BMODE_SHARE,
      clickSig.weight,
      display,
      timeS,
      true,
      clickSig.direction,
      // Compensate partial tissue coverage at the moving hinge. Limit
      // the boost to 8.5 dB as the last myocardial cell leaves the gate.
      isTdi ? TDI_DISPLAY_POWER * (1 + 6 / (1 + tissueMass / 10)) : 3.2,
      0,
      txPower,
      clickSig.instantWeight,
      2,
      {
        mode: isTdi ? 'tdi' : 'pw',
        looks: 2,
        pwClickSpreadMps: clickSig.pwSpreadMps,
        ...acquisition,
      },
    );
    if (timing) timing.spectrumPresentMs += performance.now() - tPres;
  } else {
    const tSynth = timing ? performance.now() : 0;
    const packets = options?.packets ?? (options?.onRawCw ? new SpectralPacketStream() : fallbackPackets());
    accumulateContinuousWaveSpectrum(
      samples,
      inp.spectral,
      f0MHz,
      ctx.caseDef.seed,
      timeS,
      column,
      focusCm,
      display,
      packets.cwExchange,
    );
    if (timing) timing.spectrumSynthMs += performance.now() - tSynth;
    if (origins && options?.onRawCw) {
      options.onRawCw(column, clickPoints, clickPowers, { x: dhx, y: dhy, z: dhz },
        origins, range, display, packets.cwExchange);
    }
    const tPres = timing ? performance.now() : 0;
    // onRawCw above kept a copy of the raw column: the power scales this one only
    presentSpectralColumn(
      column,
      inp.spectral,
      stripHead,
      ctx.caseDef.seed,
      f0MHz,
      1 - DUPLEX_BMODE_SHARE,
      clickSig.cwDisplayWeight,
      display,
      timeS,
      true,
      clickSig.direction,
      1,
      0,
      txPower,
      clickSig.instantWeight,
      2,
      packets.acquireCw(display, inp.spectral, f0MHz, timeS, ctx.caseDef.seed,
        theta, packets.cwExchange),
    );
    if (timing) timing.spectrumPresentMs += performance.now() - tPres;
  }
  return { column, display, origins, range, clickWeight: isTdi ? 0 : clickSig.weight };
}

/** Structures at the Doppler/M-mode cursor and the beam-flow angle at the PW/TDI gate (technique checks). */
export function computeGateInfo(
  beam: BeamFrame,
  spec: PolarFrameSpec,
  phase: number,
  structure: Uint8Array,
  ctx: StripCtx,
  gateFlow: GateFlowCache,
  flowSample: FlowSample,
  tissueSample: TissueSample,
): GateInfo {
  const inp = ctx.input;
  const ammSeg =
    inp.modality === 'm-mode' && inp.anatomicalMmode?.enabled
      ? resolveAnatomicalMmodeSegment(inp.anatomicalMmode, spec.depthCm, spec.sectorRad)
      : null;
  const theta = clampCursorTheta(inp.cursorThetaRad, spec.sectorRad);
  const li = Math.min(
    spec.lines - 1,
    Math.max(0, Math.round(((theta + spec.sectorRad / 2) / spec.sectorRad) * spec.lines - 0.5)),
  );
  const lineStructures: number[] = [];
  if (ammSeg) {
    const nAmm = Math.max(64, Math.ceil(ammSeg.spanCm / 0.08));
    if (structure.length === spec.lines * spec.samples) {
      for (let i = 0; i < nAmm; i++) {
        const frac = (i + 0.5) / nAmm;
        const xCm = ammSeg.p0.xCm + (ammSeg.p1.xCm - ammSeg.p0.xCm) * frac;
        const yCm = ammSeg.p0.yCm + (ammSeg.p1.yCm - ammSeg.p0.yCm) * frac;
        const rB = Math.hypot(xCm, yCm);
        const thB = Math.atan2(xCm, yCm);
        const liA = Math.min(
          spec.lines - 1,
          Math.max(0, Math.round(((thB + spec.sectorRad / 2) / spec.sectorRad) * spec.lines - 0.5)),
        );
        const siA = Math.min(
          spec.samples - 1,
          Math.max(0, Math.floor((rB / spec.depthCm) * spec.samples)),
        );
        const st = structure[liA * spec.samples + siA]!;
        if (st !== 0 && !lineStructures.includes(st)) lineStructures.push(st);
      }
    } else {
      const cls = sceneClassifier(ctx.scene(phase));
      for (let i = 0; i < nAmm; i++) {
        const frac = (i + 0.5) / nAmm;
        const xCm = ammSeg.p0.xCm + (ammSeg.p1.xCm - ammSeg.p0.xCm) * frac;
        const yCm = ammSeg.p0.yCm + (ammSeg.p1.yCm - ammSeg.p0.yCm) * frac;
        const pxA = beam.origin.x + beam.forward.x * yCm + beam.lateral.x * xCm;
        const pyA = beam.origin.y + beam.forward.y * yCm + beam.lateral.y * xCm;
        const pzA = beam.origin.z + beam.forward.z * yCm + beam.lateral.z * xCm;
        if (cls(pxA, pyA, pzA, tissueSample) !== 0 && tissueSample.structure !== 0) {
          if (!lineStructures.includes(tissueSample.structure)) {
            lineStructures.push(tissueSample.structure);
          }
        }
      }
    }
  } else if (structure.length === spec.lines * spec.samples) {
    for (let si = 0; si < spec.samples; si++) {
      const st = structure[li * spec.samples + si]!;
      if (st !== 0 && !lineStructures.includes(st)) lineStructures.push(st);
    }
  }
  const ct = Math.cos(theta),
    sn = Math.sin(theta);
  const r = clampGateDepth(inp.gateDepthCm, spec.depthCm);
  const dx = beam.forward.x * ct + beam.lateral.x * sn;
  const dy = beam.forward.y * ct + beam.lateral.y * sn;
  const dz = beam.forward.z * ct + beam.lateral.z * sn;
  const gateScene = ctx.scene(phase);
  const anchor = inp.modality === 'tdi' && !gateScene.testHeartClassifier
    ? tdiAnchor(gateScene.heart, ctx.tables, beam.origin, { x: dx, y: dy, z: dz }, r)
    : undefined;
  const depth = anchor ? clampGateDepth(r + tdiOffset(anchor, gateScene.heartPose), spec.depthCm) : r;
  const px = beam.origin.x + dx * depth,
    py = beam.origin.y + dy * depth,
    pz = beam.origin.z + dz * depth;
  const hf = gateScene.heart.frame;
  const hx =
    (px - hf.origin.x) * hf.ex.x + (py - hf.origin.y) * hf.ex.y + (pz - hf.origin.z) * hf.ex.z;
  const hy =
    (px - hf.origin.x) * hf.ey.x + (py - hf.origin.y) * hf.ey.y + (pz - hf.origin.z) * hf.ey.z;
  const hz =
    (px - hf.origin.x) * hf.ez.x + (py - hf.origin.y) * hf.ez.y + (pz - hf.origin.z) * hf.ez.z;
  const inScene = sceneClassifier(gateScene)(px, py, pz, tissueSample) !== 0;
  let flowPresent = false;
  let flowAngleDeg: number | null = null;
  let phaseAngleDeg: GateInfo['phaseAngleDeg'];
  if (inp.modality === 'cw') {
    const dhx = dx * hf.ex.x + dy * hf.ex.y + dz * hf.ex.z;
    const dhy = dx * hf.ey.x + dy * hf.ey.y + dz * hf.ey.z;
    const dhz = dx * hf.ez.x + dy * hf.ez.y + dz * hf.ez.z;
    const lx = beam.lateral.x * ct - beam.forward.x * sn,
      ly = beam.lateral.y * ct - beam.forward.y * sn,
      lz = beam.lateral.z * ct - beam.forward.z * sn;
    const lhx = lx * hf.ex.x + ly * hf.ex.y + lz * hf.ex.z;
    const lhy = lx * hf.ey.x + ly * hf.ey.y + lz * hf.ey.z;
    const lhz = lx * hf.ez.x + ly * hf.ez.y + lz * hf.ez.z;
    const nhx = beam.normal.x * hf.ex.x + beam.normal.y * hf.ex.y + beam.normal.z * hf.ex.z;
    const nhy = beam.normal.x * hf.ey.x + beam.normal.y * hf.ey.y + beam.normal.z * hf.ey.z;
    const nhz = beam.normal.x * hf.ez.x + beam.normal.y * hf.ez.y + beam.normal.z * hf.ez.z;
    const focusCm = spectralFocusCm(inp, spec);
    // Same receive range and 5-tap cross-beam footprint as sampleSpectralColumn, maximizing
    // projected axial speed |v·d| so the angle badge and technique checks match the jet that
    // actually drives the CW envelope.
    const cwRangeCm = cwReceiveRangeCm(spec);
    const cwKey = `cw|${beam.origin.x.toFixed(4)},${beam.origin.y.toFixed(4)},${beam.origin.z.toFixed(4)}` +
      `|${hf.origin.x},${hf.origin.y},${hf.origin.z}` +
      `|${dhx.toFixed(5)},${dhy.toFixed(5)},${dhz.toFixed(5)}|${lhx.toFixed(4)},${lhy.toFixed(4)},${lhz.toFixed(4)}` +
      `|${focusCm.toFixed(2)}|${cwRangeCm.toFixed(2)}|${ctx.modelVersion}|${ctx.tablesVersion}`;
    if (gateFlow.key !== cwKey) {
      let best = 0;
      let bestAxial = -1;
      let bx = 0,
        by = 0,
        bz = 0;
      let mitralCore = 0;
      const oxH =
        (beam.origin.x - hf.origin.x) * hf.ex.x +
        (beam.origin.y - hf.origin.y) * hf.ex.y +
        (beam.origin.z - hf.origin.z) * hf.ex.z;
      const oyH =
        (beam.origin.x - hf.origin.x) * hf.ey.x +
        (beam.origin.y - hf.origin.y) * hf.ey.y +
        (beam.origin.z - hf.origin.z) * hf.ey.z;
      const ozH =
        (beam.origin.x - hf.origin.x) * hf.ez.x +
        (beam.origin.y - hf.origin.y) * hf.ez.y +
        (beam.origin.z - hf.origin.z) * hf.ez.z;
      const halves: [number[], number[]] = [[0, 0, 0, 0], [0, 0, 0, 0]];
      const halfAxial: [number, number] = [-1, -1];
      // Pure spatial intersection probe (dz = 1 bypasses sampleFlow's 20° envelope angle cutoff so
      // placement is decoupled from beam–flow alignment, which evaluateTechnique grades via phaseAngleDeg).
      const ray = { dx: 0, dy: 0, dz: 1, mitral: 0, aorticRegurgitation: 0 };
      for (let k = 0; k < 16; k++) {
        const ph = k / 16;
        const tS = ph * ctx.tables.rrS;
        // mitral closure to opening holds the systolic jets (AS, MR, TR, LVOT) and the isovolumic AR, collinear with
        // the aortic jet; the rest of the beat holds the filling and the diastolic AR (which can outrun the forward
        // jet on an off-axis line: the systolic specs are then graded on the forward jet)
        const halfIdx = tS >= ctx.tables.timings.mvcS && tS < ctx.tables.timings.mitralOpenS ? 0 : 1;
        const half = halves[halfIdx]!;
        const diastolicRay = tS >= ctx.tables.timings.ejectionEndS ? ray : undefined;
        const sc = ctx.scene(ph);
        const cls = sceneClassifier(sc);
        const hp = sc.heartPose;
        const probeTap = (rr: number, du: number, dv: number, isCenter: boolean): number => {
          const rx = beam.origin.x + dx * rr + lx * du + beam.normal.x * dv;
          const ry = beam.origin.y + dy * rr + ly * du + beam.normal.y * dv;
          const rz = beam.origin.z + dz * rr + lz * du + beam.normal.z * dv;
          const hit = cls(rx, ry, rz, tissueSample);
          if (hit === 0 || tissueSample.tissue !== Tissue.Blood) return hit;
          const tapDiastolicRay = isCenter ? diastolicRay : undefined;
          sampleFlow(
            ctx.flow,
            ctx.tables,
            hp,
            ph,
            oxH + dhx * rr + lhx * du + nhx * dv,
            oyH + dhy * rr + lhy * du + nhy * dv,
            ozH + dhz * rr + lhz * du + nhz * dv,
            flowSample,
            tissueSample.structure,
            tapDiastolicRay,
          );
          if (!flowSample.present) return hit;
          if (tapDiastolicRay) mitralCore = Math.max(mitralCore, Math.abs(tapDiastolicRay.mitral));
          const vx = flowSample.vx;
          const vy = flowSample.vy;
          const vz = flowSample.vz;
          const sp = Math.hypot(vx, vy, vz);
          const axial = Math.abs(cwProjectedVelocity(
            rr, du, dv, vx * dhx + vy * dhy + vz * dhz,
            vx * lhx + vy * lhy + vz * lhz, vx * nhx + vy * nhy + vz * nhz,
          ));
          if (axial > bestAxial || (axial === bestAxial && sp > best)) {
            bestAxial = axial;
            best = sp;
            bx = vx;
            by = vy;
            bz = vz;
          }
          if (
            sp >= CW_PHASE_FLOW_MIN_MPS &&
            (axial > halfAxial[halfIdx]! || (axial === halfAxial[halfIdx]! && sp > half[0]!))
          ) {
            halfAxial[halfIdx] = axial;
            half[0] = sp;
            half[1] = vx;
            half[2] = vy;
            half[3] = vz;
          }
          return hit;
        };
        for (let rr = 1.5; rr <= cwRangeCm - 0.5; ) {
          const wl = Math.sqrt(cwOverlapWidthSq(rr, focusCm));
          const we = sliceHalfWidthCm(rr);
          const maxTapOffset = Math.max(0.55 * wl, 0.5 * we);
          const centerCls = probeTap(rr, 0, 0, true);
          if (
            centerCls === 2 ||
            (centerCls === 1 &&
              (tissueSample.tissue === Tissue.Blood ||
                tissueSample.structure === Structure.DescendingAorta ||
                tissueSample.sdf > -(maxTapOffset + 0.1)))
          ) {
            probeTap(rr, -0.55 * wl, 0, false);
            probeTap(rr, 0.55 * wl, 0, false);
            probeTap(rr, 0, -0.5 * we, false);
            probeTap(rr, 0, 0.5 * we, false);
          }
          rr += centerCls === 2 ? 0.25 : 0.5;
        }
      }
      gateFlow.phaseVec = halves;
      gateFlow.cwMitralCoreMps = mitralCore;
      gateFlow.key = cwKey;
      gateFlow.best = best;
      gateFlow.bx = bx;
      gateFlow.by = by;
      gateFlow.bz = bz;
      // Restore tissueSample at gate depth for consistent structure/tissue fields
      sceneClassifier(ctx.scene(phase))(px, py, pz, tissueSample);
    }
    if (gateFlow.best > 0.05) {
      flowPresent = true;
      const cos = Math.abs(
        (gateFlow.bx * dhx + gateFlow.by * dhy + gateFlow.bz * dhz) / gateFlow.best,
      );
      flowAngleDeg = (Math.acos(Math.min(1, cos)) * 180) / Math.PI;
    }
    const halfAngle = (h: number[] | undefined): number | null =>
      h && h[0]! >= CW_PHASE_FLOW_MIN_MPS
        ? (Math.acos(Math.min(1, Math.abs((h[1]! * dhx + h[2]! * dhy + h[3]! * dhz) / h[0]!))) * 180) / Math.PI
        : null;
    phaseAngleDeg = { systole: halfAngle(gateFlow.phaseVec?.[0]), diastole: halfAngle(gateFlow.phaseVec?.[1]) };
  } else if (inp.modality === 'tdi') {
    // Cache the whole trajectory by its ED reference in the acquired
    // heart frame. Inspiration moves that reference relative to the beam.
    const dhx = dx * hf.ex.x + dy * hf.ex.y + dz * hf.ex.z;
    const dhy = dx * hf.ey.x + dy * hf.ey.y + dz * hf.ey.z;
    const dhz = dx * hf.ez.x + dy * hf.ez.y + dz * hf.ez.z;
    const atEd = (coord: number, direction: number) => (coord + (r - depth) * direction).toFixed(5);
    const tdiKey = `tdi|${atEd(hx, dhx)},${atEd(hy, dhy)},${atEd(hz, dhz)}|${dhx},${dhy},${dhz}|${ctx.modelVersion}|${ctx.tablesVersion}`;
    if (gateFlow.key !== tdiKey) {
      const counts = new Map<number, number>();
      let hits = 0;
      // systole, e′ (before the atrial wave) and the whole of diastole (the fallback when no phase lands before a′)
      const halves: [number[], number[], number[]] = [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]];
      const { ejectionStartS, ejectionEndS, mitralOpenS, hasAWave, aStartS } = ctx.tables.timings;
      const earlyEndS = hasAWave ? aStartS : ctx.tables.rrS;
      for (let k = 0; k < 16; k++) {
        const sc = ctx.scene(k / 16);
        const dr = clampGateDepth(r + tdiOffset(anchor, sc.heartPose), spec.depthCm) - depth;
        const inPh = sceneClassifier(sc)(px + dx * dr, py + dy * dr, pz + dz * dr, tissueSample) !== 0;
        if (inPh && tissueSample.tissue === Tissue.Myocardium) {
          hits++;
          counts.set(tissueSample.structure, (counts.get(tissueSample.structure) ?? 0) + 1);
          // the wall's own motion, s′ in ejection and e′ from mitral opening to a′ (not the isovolumic transients)
          const tS = (k / 16) * ctx.tables.rrS;
          const into =
            tS >= ejectionStartS && tS <= ejectionEndS
              ? [halves[0]]
              : tS >= mitralOpenS
                ? tS < earlyEndS ? [halves[1], halves[2]] : [halves[2]]
                : [];
          if (into.length) {
            const tv = sampleTissueVelocity(
              ctx.heart, ctx.tables, k / 16, hx + dr * dhx, hy + dr * dhy, hz + dr * dhz,
              tissueSample.structure, sc.heartPose.swingX,
            );
            const sp = Math.hypot(tv.vx, tv.vy, tv.vz);
            for (const half of into)
              if (sp > half[0]!) {
                half[0] = sp;
                half[1] = tv.vx;
                half[2] = tv.vy;
                half[3] = tv.vz;
              }
          }
        }
      }
      gateFlow.phaseVec = [halves[0], halves[1][0]! > 0 ? halves[1] : halves[2]];
      let dominant = 0;
      let maxCount = 0;
      for (const [stId, cnt] of counts) {
        if (cnt > maxCount) {
          maxCount = cnt;
          dominant = stId;
        }
      }
      gateFlow.key = tdiKey;
      gateFlow.best = hits;
      gateFlow.peakStructure = hits >= 4 ? dominant : undefined;
      sceneClassifier(ctx.scene(phase))(px, py, pz, tissueSample);
    }
    const onMyoNow = inScene && tissueSample.tissue === Tissue.Myocardium;
    if (onMyoNow || (gateFlow.best >= 4 && gateFlow.peakStructure !== undefined)) {
      flowPresent = true;
      const halfAngle = (h: number[] | undefined): number | null =>
        h && h[0]! > 0.005
          ? (Math.acos(Math.min(1, Math.abs((h[1]! * dhx + h[2]! * dhy + h[3]! * dhz) / h[0]!))) * 180) / Math.PI
          : null;
      phaseAngleDeg = { systole: halfAngle(gateFlow.phaseVec?.[0]), diastole: halfAngle(gateFlow.phaseVec?.[1]) };
      // the badge follows the site's own measurement: S′ at the right-heart annulus, e′ elsewhere; else the LV long axis
      const st = gateFlow.peakStructure;
      const rvSite =
        st === Structure.RvWall || st === Structure.TricuspidAnnulus || st === Structure.RvPapillary || st === Structure.RaWall;
      flowAngleDeg =
        (rvSite ? phaseAngleDeg.systole ?? phaseAngleDeg.diastole : phaseAngleDeg.diastole ?? phaseAngleDeg.systole) ??
        (Math.acos(Math.min(1, Math.abs(dhz))) * 180) / Math.PI;
    }
  } else if (inp.modality === 'pw' || (inScene && tissueSample.tissue === Tissue.Blood)) {
    // A frozen PW frame can show a cusp at the gate. Evaluate the actual site over the
    // beat even then, so a moved gate cannot inherit the previous sample's systolic result.
    // Cache peak flow vector & structure over the cycle for this heart-frame gate position.
    const gateKey = `${hx.toFixed(5)},${hy.toFixed(5)},${hz.toFixed(5)}|${dx.toFixed(5)},${dy.toFixed(5)},${dz.toFixed(5)}|${inp.spectral.gateLengthCm}|${ctx.modelVersion}|${ctx.tablesVersion}`;
    if (gateFlow.key !== gateKey) {
      let best = 0;
      let bx = 0,
        by = 0,
        bz = 0;
      let peakStructure = tissueSample.structure;
      let systolicSpeed = 0;
      let inSamJet = false;
      const gatePoint = { x: hx, y: hy, z: hz };
      const ejection: NonNullable<GateInfo['pwEjection']> = {
        structure: Structure.None,
        flowAngleDeg: null,
      };
      const { ejectionStartS, ejectionEndS } = ctx.tables.timings;
      const dhx = dx * hf.ex.x + dy * hf.ex.y + dz * hf.ex.z;
      const dhy = dx * hf.ey.x + dy * hf.ey.y + dz * hf.ey.z;
      const dhz = dx * hf.ez.x + dy * hf.ez.y + dz * hf.ez.z;
      for (let k = 0; k < 16; k++) {
        const ph = k / 16;
        const sc = ctx.scene(ph);
        const cls = sceneClassifier(sc);
        const inPh = cls(px, py, pz, tissueSample) !== 0;
        if (!inPh || tissueSample.tissue !== Tissue.Blood) continue;
        const gateSt = tissueSample.structure;
        sampleFlow(ctx.flow, ctx.tables, sc.heartPose, ph, hx, hy, hz, flowSample, gateSt);
        const sp = Math.hypot(flowSample.vx, flowSample.vy, flowSample.vz);
        const time = ph * ctx.tables.rrS;
        const projected = flowSample.vx * dhx + flowSample.vy * dhy + flowSample.vz * dhz;
        if (ctx.flow.lvotObstruction?.dynamic && ventricularBlood(gateSt) &&
            projected > 0.05 && !inSamJet &&
            gateInSamAcceleration(ctx.flow, ctx.tables, sc.heartPose, ph, gatePoint, inp.spectral.gateLengthCm)) {
          inSamJet = true;
        }
        if (
          flowSample.present &&
          sp > Math.max(0.05, systolicSpeed) &&
          projected > 0 &&
          time >= ejectionStartS &&
          time <= ejectionEndS
        ) {
          systolicSpeed = sp;
          ejection.flowAngleDeg = (Math.acos(Math.min(1, projected / sp)) * 180) / Math.PI;
          ejection.structure =
            ventricularBlood(gateSt) &&
            insideLvot(lvotSectionAt(ctx.flow, sc.heartPose, gatePoint), ctx.flow.lvotObstruction?.dynamic)
              ? Structure.Lvot
              : gateSt;
        }
        if (flowSample.present && sp > best) {
          best = sp;
          bx = flowSample.vx;
          by = flowSample.vy;
          bz = flowSample.vz;
          peakStructure = gateSt;
        }
      }
      if (ctx.flow.lvotObstruction?.dynamic && ejection.structure === Structure.Lvot)
        ejection.samSite = inSamJet ? 'accelerating' : 'proximal';
      gateFlow.ejection = ejection;
      gateFlow.key = gateKey;
      gateFlow.best = best;
      gateFlow.bx = bx;
      gateFlow.by = by;
      gateFlow.bz = bz;
      gateFlow.peakStructure = peakStructure;
      // Restore tissueSample at the displayed phase
      sceneClassifier(ctx.scene(phase))(px, py, pz, tissueSample);
    }
    if (gateFlow.best > 0.05) {
      flowPresent = true;
      const dhx = dx * hf.ex.x + dy * hf.ex.y + dz * hf.ex.z;
      const dhy = dx * hf.ey.x + dy * hf.ey.y + dz * hf.ey.z;
      const dhz = dx * hf.ez.x + dy * hf.ez.y + dz * hf.ez.z;
      const cos = Math.abs((gateFlow.bx * dhx + gateFlow.by * dhy + gateFlow.bz * dhz) / gateFlow.best);
      flowAngleDeg = (Math.acos(Math.min(1, cos)) * 180) / Math.PI;
    }
  }
  // the M-line against the LV minor axis: the long axis projected into the image plane, and the sine of its angle to the
  // ray. The PLAX window lies 20-26° off the short axis, so a line through the mitral tips cuts the cavity obliquely
  let lvAxisObliquityDeg: number | undefined;
  let annularMotionAngleDeg: number | undefined;
  if (inp.modality === 'm-mode' || inp.modality === 'cmm') {
    const ezf = dot(hf.ez, beam.forward);
    const ezl = dot(hf.ez, beam.lateral);
    const n = Math.hypot(ezf, ezl);
    const dirF = ammSeg ? ammSeg.dir.y : ct;
    const dirL = ammSeg ? ammSeg.dir.x : sn;
    const lineZ = ezf * dirF + ezl * dirL;
    if (n > 1e-6)
      lvAxisObliquityDeg = radToDeg(Math.asin(Math.min(1, Math.abs(lineZ) / n)));

    // ED to pulmonary closure at the lateral tricuspid hinge. The septal edge is
    // fixed, so the lateral edge moves inward by the full diameter change at fixed y.
    const { heart } = gateScene;
    const a = heartAnchors(heart);
    const end = ctx.tables.timings.pulmonaryCloseS / ctx.tables.rrS;
    const ed = annularKinematics(ctx.tables, 0);
    const es = annularKinematics(ctx.tables, end);
    const inward = 2 * a.tvR * tvShortening(es.ringContraction - ed.ringContraction, a.rvRadialScale);
    const excursionX = inward + heartSwingX(heart, end) - heartSwingX(heart, 0);
    const excursionZ = a.rvTapseCm * (es.rv.position - ed.rv.position);
    const excursion = Math.hypot(excursionX, excursionZ);
    if (excursion > 1e-6) {
      const lineX = dot(hf.ex, beam.forward) * dirF + dot(hf.ex, beam.lateral) * dirL;
      const projection = lineX * excursionX + lineZ * excursionZ;
      annularMotionAngleDeg = radToDeg(Math.acos(Math.min(1, Math.abs(projection) / excursion)));
    }
  }
  // Both sides of the diaphragm share one tissue ID. Along the abdominal segment
  // antegrade flow is caudal (−Y), so a cranially directed beam sees positive flow.
  const descendingGate = inp.modality === 'pw' && tissueSample.structure === Structure.DescendingAorta;
  const depthBelowDiaphragm = descendingGate ? abdominalAortaDepthCm(gateScene.thorax, py) : 0;
  const abdominal = depthBelowDiaphragm > 0 && depthBelowDiaphragm <= ABDOMINAL_LENGTH_CM &&
    windowFromSkin(inp.probe.u, inp.probe.v) === 'subcostal';
  return {
    ...(descendingGate ? { abdominalAntegradeSign: abdominal ? (dy > 0 ? 1 : -1) : null } : {}),
    thetaRad: theta,
    depthCm: r,
    ...(anchor ? { trackedDepthCm: depth } : {}),
    structure: inScene ? tissueSample.structure : 0,
    tissue: inScene ? tissueSample.tissue : 0,
    peakFlowStructure:
      (inp.modality === 'pw' || inp.modality === 'tdi') && flowPresent
        ? (gateFlow.peakStructure ?? (inScene && tissueSample.tissue === Tissue.Myocardium ? tissueSample.structure : undefined))
        : undefined,
    flowPresent,
    flowAngleDeg,
    ...(inp.modality === 'pw' ? { pwEjection: gateFlow.ejection } : {}),
    ...(inp.modality === 'cw' ? { cwMitralCoreMps: gateFlow.cwMitralCoreMps ?? 0 } : {}),
    ...(phaseAngleDeg ? { phaseAngleDeg } : {}),
    lineStructures,
    ...(lvAxisObliquityDeg !== undefined ? { lvAxisObliquityDeg } : {}),
    ...(annularMotionAngleDeg !== undefined ? { annularMotionAngleDeg } : {}),
  };
}
