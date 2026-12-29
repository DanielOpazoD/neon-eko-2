import { smoothstep, type Vec3 } from '@/core/vec3';
import type { HeartModel, HeartPose } from '@/simulator/anatomy/heartModel';
import { Structure, Tissue } from '@/simulator/anatomy/tissue';
import { sampleTable, type BeatTables } from '@/simulator/cardiac-cycle/cycleModel';
import type { BeamFrame, ProbeControl } from '@/simulator/probe/pose';
import { sliceHalfWidthCm } from '@/simulator/renderer/acoustic/acoustics';
import {
  computeDopplerBoxBounds,
  type DeferredDopplerRequest,
} from '@/simulator/renderer/gpu/deferredDoppler';
import type { Webgl2Renderer } from '@/simulator/renderer/gpu/webgl2Renderer';
import { TRANS_DECODE } from '@/simulator/renderer/transmissionCode';
import type { PolarFrame, PolarFrameSpec, Scene } from '@/simulator/renderer/types';
import { persistenceOverTime } from '@/simulator/renderer/postprocess/consolePipeline';
import {
  FLOW_MASK_MR_JET,
  FLOW_MASK_MR_PISA,
  FLOW_MASK_TR_JET,
  FLOW_MASK_TR_PISA,
  prepareClutterContext,
  sampleClutterAxialVelocity,
  sampleFlow,
  sampleRegurgitantJets,
  sampleTrFlow,
  trRegurgitantOrigin,
  type FlowFieldParams,
  type FlowSample,
} from '@/simulator/doppler/flow-primitives/flowField';
import {
  inMitralPocket,
  mitralInletWeight,
  mitralJetAngle,
  mitralRegurgitantOrigin,
  mrJetInitialDirection,
} from '@/simulator/doppler/flow-primitives/regurgitantJets';
import {
  allocColorField,
  colorBloomSamples,
  colorGateWidthMps,
  computeColorField,
  type ColorField,
  type ColorVelocitySample,
  type ColorSettings,
} from '@/simulator/doppler/color/colorDoppler';
import type { CineFrame } from './cineBuffer';
import { colorLinePhaseOffset, pairedTransmitIndex, wrapPhase } from '@/simulator/doppler/color/colorSweep';
import { colorFrameTimeS, colorReceiveLines } from '@/simulator/renderer/frameRate';
import { colorSignalPowerGain } from './acousticOutputModes';
import { MR_ELEV_MAX_ABS_NHZ, mrProximalElevationCm } from '../doppler/color/mitralElevation';
import {
  colorAcquisitionKey,
  colorCpuAcquisitionKey,
  colorGeometryKey,
} from './acquisitionKeys';

export interface ColorUpdateContext {
  frame: PolarFrame;
  scene: Scene;
  heart: HeartModel;
  flow: FlowFieldParams;
  tables: BeatTables;
  beam: BeamFrame;
  spec: PolarFrameSpec;
  phase: number;
  probe: ProbeControl;
  color: ColorSettings;
  frequencyMHz: number;
  harmonics: boolean;
  modelVersion: number;
  timeS: number;
  frameIntervalS: number;
  seed: number;
  /**
   * Duration (s) of the colour frame's sweep across the box (`colorFrameTimeS`): each colour line reads the flow at its
   * own instant, centred on `phase` (colorSweep.ts). Zero or absent: every line at `phase`.
   */
  sweepS?: number;
  /**
   * Factor the console's transmit power puts on the colour echoes against the receiver noise (`colorSignalPowerGain` of
   * the acquisition, exactly 1 at full power), on the CPU field and on the GPU's Pass D1 alike. Absent = 1.
   */
  signalPower?: number;
}

/** Phase of each polar line of the box [liMin, liMax] for a sweep, the frame's phase without one. */
function linePhases(
  phase: number,
  liMin: number,
  liMax: number,
  sweepS: number | undefined,
  rrS: number,
  out: Float64Array,
  color: ColorSettings,
): void {
  const receivers = color.parallelReceive ? colorReceiveLines(color) : 0;
  for (let li = liMin; li <= liMax; li++)
    out[li - liMin] = wrapPhase(phase + colorLinePhaseOffset(li, liMin, liMax, sweepS ?? 0, rrS, receivers));
}

/**
 * The beam in the heart frame, where the flow field and the wall's velocity are sampled: its origin, and the direction of
 * the polar line last selected with `line`. One helper for every colour sampling loop (the GPU's raw box, the CPU field,
 * a frozen frame's re-formed field and the backend comparison), which each recomputed it by hand.
 */
export class HeartFrameBeam {
  readonly ox: number;
  readonly oy: number;
  readonly oz: number;
  /** Beam elevation plane normal in heart-frame coordinates (unit vector). */
  readonly nhx: number;
  readonly nhy: number;
  readonly nhz: number;
  dx = 0;
  dy = 0;
  dz = 0;
  // Bistatic Doppler shift is proportional to v·(uTx + uRx)/2. Sample positions still follow uRx.
  ax = 0;
  ay = 0;
  az = 0;
  private readonly receivers: number;
  private readonly first: number;
  private readonly last: number;
  private transmit = -1;
  private tx = 0;
  private ty = 0;
  private tz = 0;
  private li = -1;

  constructor(
    private readonly heart: HeartModel,
    private readonly beam: BeamFrame,
    private readonly spec: PolarFrameSpec,
    color?: ColorSettings,
  ) {
    this.receivers = color?.parallelReceive ? colorReceiveLines(color) : 0;
    const box = this.receivers && color ? computeDopplerBoxBounds(spec, color) : null;
    this.first = box?.liMin ?? 0;
    this.last = box?.liMax ?? 0;
    const hf = heart.frame;
    const ox = beam.origin.x - hf.origin.x,
      oy = beam.origin.y - hf.origin.y,
      oz = beam.origin.z - hf.origin.z;
    this.ox = ox * hf.ex.x + oy * hf.ex.y + oz * hf.ex.z;
    this.oy = ox * hf.ey.x + oy * hf.ey.y + oz * hf.ey.z;
    this.oz = ox * hf.ez.x + oy * hf.ez.y + oz * hf.ez.z;
    this.nhx = beam.normal.x * hf.ex.x + beam.normal.y * hf.ex.y + beam.normal.z * hf.ex.z;
    this.nhy = beam.normal.x * hf.ey.x + beam.normal.y * hf.ey.y + beam.normal.z * hf.ey.z;
    this.nhz = beam.normal.x * hf.ez.x + beam.normal.y * hf.ez.y + beam.normal.z * hf.ez.z;
  }

  /** Point the direction along polar line `li` (cached: a no-op when it already is). */
  line(li: number): void {
    if (li === this.li) return;
    this.li = li;
    const { sectorRad, lines } = this.spec;
    const theta = -sectorRad / 2 + (sectorRad * (li + 0.5)) / lines;
    const ct = Math.cos(theta),
      sn = Math.sin(theta);
    const b = this.beam,
      hf = this.heart.frame;
    const dx = b.forward.x * ct + b.lateral.x * sn;
    const dy = b.forward.y * ct + b.lateral.y * sn;
    const dz = b.forward.z * ct + b.lateral.z * sn;
    this.dx = dx * hf.ex.x + dy * hf.ex.y + dz * hf.ex.z;
    this.dy = dx * hf.ey.x + dy * hf.ey.y + dz * hf.ey.z;
    this.dz = dx * hf.ez.x + dy * hf.ez.y + dz * hf.ez.z;
    if (!this.receivers) {
      this.ax = this.dx;
      this.ay = this.dy;
      this.az = this.dz;
      return;
    }
    const group = pairedTransmitIndex(li, this.first, this.last, this.receivers);
    if (group !== this.transmit) {
      this.transmit = group;
      const firstRx = 2 * group, count = Math.min(2, this.receivers - firstRx);
      const mid = (firstRx + count / 2) / this.receivers;
      const angle = ((this.first + mid * (this.last - this.first + 1)) / lines - 0.5) * sectorRad;
      const c = Math.cos(angle), s = Math.sin(angle);
      const x = b.forward.x * c + b.lateral.x * s;
      const y = b.forward.y * c + b.lateral.y * s;
      const z = b.forward.z * c + b.lateral.z * s;
      this.tx = x * hf.ex.x + y * hf.ex.y + z * hf.ex.z;
      this.ty = x * hf.ey.x + y * hf.ey.y + z * hf.ey.z;
      this.tz = x * hf.ez.x + y * hf.ez.y + z * hf.ez.z;
    }
    this.ax = (this.dx + this.tx) / 2;
    this.ay = (this.dy + this.ty) / 2;
    this.az = (this.dz + this.tz) / 2;
  }
}

/** What sampling the colour input of a polar frame reads: the frame's tissue map, its beat and its beam. */
export interface ColorSamplingInput {
  color?: ColorSettings;
  frame: PolarFrame;
  scene: Scene;
  heart: HeartModel;
  flow: FlowFieldParams;
  tables: BeatTables;
  beam: BeamFrame;
  spec: PolarFrameSpec;
  phase: number;
}

const MR_ELEV_MAX_STEP_CM = 0.66;
const MR_ELEV_CENTRAL_LA_MAX_STEP_CM = 0.84;
const MR_ELEV_SLICE_MULT = 2.0;
const MR_ELEV_CENTRAL_LA_SLICE_MULT = 3.0;
/** Distance behind mitral annulus (cm) over which off-plane LA elevation smoothly fades to preserve focused-view area. */
const MR_ELEV_LA_FADE_START_CM = 1.1;
const MR_ELEV_LA_FADE_END_CM = 2.1;
/** Deeper dilated-LA elevation fade for central functional MR running parallel to canonical A4C. */
const MR_ELEV_CENTRAL_LA_FADE_START_CM = 2.8;
const MR_ELEV_CENTRAL_LA_FADE_END_CM = 4.6;
/** Depth-invariant Gaussian beam weights at ±0.5·eStep and ±1.0·eStep (monotonic off-plane decay). */
const MR_ELEV_LA_W1 = Math.exp(-0.5 * (1.0 / 1.14) ** 2);
const MR_ELEV_LA_W2 = Math.exp(-0.5 * (2.0 / 1.14) ** 2);
const MR_ELEV_CENTRAL_LA_W1 = Math.exp(-0.5 * (1.0 / 1.65) ** 2);
const MR_ELEV_CENTRAL_LA_W2 = Math.exp(-0.5 * (2.0 / 1.65) ** 2);
const MR_ELEV_LV_W1 = Math.exp(-0.5 * (1.0 / 2.8) ** 2);
const MR_ELEV_LV_W2 = Math.exp(-0.5 * (2.0 / 2.8) ** 2);
const MR_ELEV_CENTRAL_LV_W1 = Math.exp(-0.5 * (1.0 / 3.2) ** 2);
const MR_ELEV_CENTRAL_LV_W2 = Math.exp(-0.5 * (2.0 / 3.2) ** 2);
const TR_ELEV_RV_MAX_STEP_CM = 0.75;
const TR_ELEV_RV_SLICE_MULT = 2.6;
const TR_ELEV_RV_W1 = Math.exp(-0.5 * (1.0 / 2.6) ** 2);
const TR_ELEV_RV_W2 = Math.exp(-0.5 * (2.0 / 2.6) ** 2);
const MR_ELEV_LA_MAX_DIST_SQ = 6.5 * 6.5;
const TR_ELEV_RA_FADE_START_CM = 2.4;
const TR_ELEV_RA_FADE_END_CM = 4.2;
const TR_ELEV_RA_MAX_DIST_SQ = 6.2 * 6.2;

/** Module-scope scratch sample reused across all elevation queries (zero per-frame / per-call allocation). */
const MR_ELEV_TMP: FlowSample = { vx: 0, vy: 0, vz: 0, dispersion: 0, present: 0 };

/**
 * The displaced samples can see different portions of a prolapsing slit. Their peak
 * envelope, taken without regard to station, projects the entire slit into the neck.
 * Weight those returns by the projected jet radius where the centre of the
 * orifice misses the plane or the beam resolves the axial flow in both flanks.
 * Keep the proximal hemisphere and developed plume.
 */
function projectedThroatWeight(
  flow: FlowFieldParams, hp: HeartPose, hb: HeartFrameBeam,
  dx: number, dy: number, dz: number, d2: number, q: number, v: number,
): number {
  if (!flow.mrProlapseGapCm || d2 > 3) return 1;
  const radius = Math.sqrt(q / (100 * v * Math.PI));
  const h = dx * hb.nhx + dy * hb.nhy + dz * hb.nhz;
  const miss = smoothstep(1.2 * radius, 1.8 * radius, Math.abs(h));
  const dir = mrJetInitialDirection(mitralJetAngle(flow, hp));
  const axial = Math.abs(dir.x * hb.ax + dir.y * hb.ay + dir.z * hb.az);
  const aligned = smoothstep(0.35, 0.68, axial);
  if (miss === 0 && aligned === 0) return 1;
  const dotN = dir.x * hb.nhx + dir.y * hb.nhy + dir.z * hb.nhz;
  const len2 = 1 - dotN * dotN;
  if (len2 < 0.25) return 1;
  const s = (dx * dir.x + dy * dir.y + dz * dir.z - h * dotN) / len2;
  if (s <= 0) return 1;
  const across = Math.sqrt(Math.max(0, d2 - h * h - s * s * len2));
  const overlap = miss * smoothstep(0, 0.15, s);
  // Beyond a fully missed orifice only the unresolved end of the slit
  // contributes. Taper the partial-volume loss as the plume spreads.
  const partial = 1 - 0.1 * overlap * (1 - smoothstep(1, 3, d2));
  const neck = Math.max(miss, aligned) * smoothstep(0, 0.10, s) * (1 - smoothstep(0.35, 0.65, s));
  return partial * (1 - neck * smoothstep(0.80 * radius, 1.04 * radius, across));
}

/**
 * Fundamental-frequency Color Doppler Gaussian-weighted multi-step elevational slice integration for
 * systolic MR jets and PISA. Shared by CPU `colorSampler` and GPU `sampleColorFlowBox` so CPU,
 * WebGL2 deferred Doppler, and `reconstructCineColor` stay 1:1 identical. Evaluates `sampleRegurgitantJets`
 * at ±0.5·eStep and ±1.0·eStep along the beam elevation normal with Gaussian amplitude weighting for
 * monotonic off-plane decay, fast squared-distance & upper-bound pruning, and strict chamber containment
 * (crossing the chamber-label seam only in the moving coaptation pocket).
 */
function integrateMrElevationSlice(
  flow: FlowFieldParams,
  tables: BeatTables,
  hp: HeartPose,
  phase: number,
  hx: number,
  hy: number,
  hz: number,
  r: number,
  hb: HeartFrameBeam,
  bloodStructure: Structure.LvCavity | Structure.LaCavity,
  orig: Vec3,
  hasMrOrifice: boolean,
  mrQ: number,
  mrV: number,
  mrPisaRMax: number,
  fs: FlowSample,
): void {
  const ux = hx - hp.swingX;
  const dx0 = ux - orig.x;
  const dy0 = hy - orig.y;
  const dz0 = hz - orig.z;
  const d2 = dx0 * dx0 + dy0 * dy0 + dz0 * dz0;
  const isLa = bloodStructure === Structure.LaCavity;
  const isCentralMr = Math.abs(flow.mrJetDirRad) < 0.18;
  const lvMaxStep = mrProximalElevationCm(isCentralMr);
  const lvW1 = isCentralMr ? MR_ELEV_CENTRAL_LV_W1 : MR_ELEV_LV_W1;
  const lvW2 = isCentralMr ? MR_ELEV_CENTRAL_LV_W2 : MR_ELEV_LV_W2;

  let zScale = 1;
  let distBlend = 0;
  if (isLa) {
    const dzAnn = hp.zAnn - hz;
    const fadeStart = isCentralMr ? MR_ELEV_CENTRAL_LA_FADE_START_CM : MR_ELEV_LA_FADE_START_CM;
    const fadeEnd = isCentralMr ? MR_ELEV_CENTRAL_LA_FADE_END_CM : MR_ELEV_LA_FADE_END_CM;
    if (hz > orig.z + 1.2 || dzAnn >= fadeEnd || d2 > MR_ELEV_LA_MAX_DIST_SQ) return;
    if (dzAnn > fadeStart) {
      const u = (dzAnn - fadeStart) / (fadeEnd - fadeStart);
      zScale = 1 - u * u * (3 - 2 * u);
    }
    // Keep proximal neck (dzAnn <= 1.0 cm) 100% sharp for VC & monotonic fanning while capturing
    // far-field elevation breadth of central functional MR jets running parallel to canonical A4C.
    if (isCentralMr && dzAnn > 1.0) {
      const du = Math.min(1, (dzAnn - 1.0) / 0.65);
      distBlend = du * du * (3 - 2 * du);
    }
  } else {
    const coarseBound = mrPisaRMax + lvMaxStep;
    if (d2 > coarseBound * coarseBound || dz0 < -1.1 - lvMaxStep) return;
  }

  const pocketReach = 0.75 + lvMaxStep;
  const nearPocketPisa =
    isLa &&
    hasMrOrifice &&
    hz > orig.z - lvMaxStep &&
    hz < orig.z + 1.1 + lvMaxStep &&
    dx0 * dx0 + dy0 * dy0 < pocketReach * pocketReach;
  // The receiving cell and the displaced sample must see the same open inlet.
  // A strong out-of-plane return must not jump over the back of a leaflet.
  const inlet = mitralInletWeight(hp, orig, dx0, dy0, Math.max(0, dz0), !!flow.mrProlapseGapCm);
  if (!isLa && dz0 > 0 && inlet === 0) return;
  const aperture = projectedThroatWeight(flow, hp, hb, dx0, dy0, dz0, d2, mrQ, mrV);
  // The gate at zero elevation is one sample of the same aperture.
  // Only weight the free stream inside the moving coaptation pocket.
  if (aperture < 1 && fs.present && inMitralPocket(hp, dx0, dy0, dz0)) {
    fs.vx *= aperture;
    fs.vy *= aperture;
    fs.vz *= aperture;
    if (fs.mixingWidthMps) fs.mixingWidthMps *= aperture;
    if (aperture === 0) fs.present = 0;
  }
  if (aperture === 0) return;

  let bestSpeedSq = fs.present ? fs.vx * fs.vx + fs.vy * fs.vy + fs.vz * fs.vz : 0;
  let bestVx = fs.present ? fs.vx : 0;
  let bestVy = fs.present ? fs.vy : 0;
  let bestVz = fs.present ? fs.vz : 0;
  let bestDisp = fs.present ? fs.dispersion : 0;
  let bestMix = fs.present ? (fs.mixingWidthMps ?? 0) : 0;
  let bestHas = fs.present > 0;
  // Smooth transition from peak-preserving pocket/VC aggregation (plumeBlend=0 near orifice) to
  // energy-weighted elevation averaging in the receiving LA chamber (plumeBlend=1 past 1.35 cm).
  const dOrig = Math.sqrt(d2);
  const plumeU = isLa ? Math.min(1, Math.max(0, (dOrig - 0.65) / 0.7)) : 0;
  const plumeBlend = plumeU * plumeU * (3 - 2 * plumeU);
  let accW = plumeBlend > 0 && fs.present && bestSpeedSq > 1e-6 ? bestSpeedSq : 0;
  let accVx = accW * fs.vx;
  let accVy = accW * fs.vy;
  let accVz = accW * fs.vz;
  let accDisp = accW * fs.dispersion;
  let accMix = accW * (fs.mixingWidthMps ?? 0);
  let accMaxSpeed = accW > 0 ? Math.sqrt(bestSpeedSq) : 0;
  const laW1 = MR_ELEV_LA_W1 + distBlend * (MR_ELEV_CENTRAL_LA_W1 - MR_ELEV_LA_W1);
  const laW2 = MR_ELEV_LA_W2 + distBlend * (MR_ELEV_CENTRAL_LA_W2 - MR_ELEV_LA_W2);
  const w1 = (isLa ? laW1 : lvW1) * zScale;
  const w1Bound = (isLa && !nearPocketPisa ? laW1 : lvW1) * zScale;
  const maxV1 = w1Bound * mrV;
  if (w1Bound <= 0.01 || (plumeBlend <= 0 && maxV1 * maxV1 <= bestSpeedSq)) return;

  const sliceHalf = sliceHalfWidthCm(r);
  const laMaxStep = MR_ELEV_MAX_STEP_CM + distBlend * (MR_ELEV_CENTRAL_LA_MAX_STEP_CM - MR_ELEV_MAX_STEP_CM);
  const laSliceMult = MR_ELEV_SLICE_MULT + distBlend * (MR_ELEV_CENTRAL_LA_SLICE_MULT - MR_ELEV_SLICE_MULT);
  const eStepLa = Math.min(laMaxStep, laSliceMult * sliceHalf);
  const eStepLv = mrProximalElevationCm(isCentralMr, sliceHalf);
  const eStep = !isLa || (nearPocketPisa && hz > orig.z) ? eStepLv : eStepLa;
  if (!isLa) {
    const tightBound = mrPisaRMax + eStep;
    if (d2 > tightBound * tightBound || dz0 < -1.1 - eStep) return;
  }
  const w2 = (isLa ? laW2 : lvW2) * zScale;
  const w2Bound = (isLa && !nearPocketPisa ? laW2 : lvW2) * zScale;
  const pisaRMaxSq = mrPisaRMax * mrPisaRMax;
  const pisaK = mrQ / (200 * Math.PI);
  // The full hemisphere bounds the speed beyond √2 radii, or one
  // diameter when the P2 hood constrains proximal convergence.
  const nearDiskSq = (flow.mrProlapseGapCm ? 8 : 4) * pisaK / mrV;
  const tmp = MR_ELEV_TMP;

  for (let k = 0; k < 2; k++) {
    const offAbs = k === 0 ? 0.5 * eStep : eStep;
    const w = k === 0 ? w1 : w2;
    const wBound = k === 0 ? w1Bound : w2Bound;
    if (wBound <= 0.01) continue;
    const maxV = wBound * mrV;
    if (plumeBlend <= 0 && maxV * maxV <= bestSpeedSq) continue;

    for (let s = -1; s <= 1; s += 2) {
      const off = s * offAbs;
      const ex = ux + hb.nhx * off;
      const ey = hy + hb.nhy * off;
      const ez = hz + hb.nhz * off;
      let mask: number;
      let sampleW = w;
      let isPocketPisa = false;
      const dex = ex - orig.x;
      const dey = ey - orig.y;
      const dez = ez - orig.z;
      const inPocket = hasMrOrifice && inMitralPocket(hp, dex, dey, dez);
      if (isLa) {
        if (ez > orig.z && !inPocket) continue;
        // Inside the prolapse pocket on the proximal PISA side (ez > orig.z), keep weight continuous
        // with the adjacent LvCavity PISA elevation shell so the hourglass never splits at the leaflet seam.
        if (inPocket && ez > orig.z) {
          isPocketPisa = true;
          sampleW = (k === 0 ? lvW1 : lvW2) * zScale * inlet;
        }
        mask = inPocket ? FLOW_MASK_MR_JET | FLOW_MASK_MR_PISA : FLOW_MASK_MR_JET;
      } else if (dez <= 0) {
        // A central jet can be parallel to A4C yet a centimetre out of the
        // anatomical cut. Keep the full ventricular aperture to the annulus.
        if (!inPocket) continue;
        mask = FLOW_MASK_MR_JET;
      } else {
        if (dz0 <= 0 && !inPocket) continue;
        sampleW *= inlet;
        const de2 = dex * dex + dey * dey + dez * dez;
        if (de2 >= pisaRMaxSq) continue;
        const vPisaCap = sampleW * (de2 < nearDiskSq ? mrV : pisaK / de2);
        if (vPisaCap * vPisaCap <= bestSpeedSq || vPisaCap <= 0.03 * w) continue;
        mask = FLOW_MASK_MR_PISA;
      }
      tmp.vx = 0;
      tmp.vy = 0;
      tmp.vz = 0;
      tmp.dispersion = 0;
      tmp.mixingWidthMps = 0;
      tmp.present = 0;
      sampleRegurgitantJets(flow, tables, hp, phase, ex, ey, ez, tmp, mask);
      if (!tmp.present) continue;
      sampleW *= aperture;
      const wx = tmp.vx * sampleW;
      const wy = tmp.vy * sampleW;
      const wz = tmp.vz * sampleW;
      const speedSq = wx * wx + wy * wy + wz * wz;
      const dispW = isLa && !isPocketPisa ? Math.sqrt(sampleW) : sampleW;
      // The stream in the ventricular tent is still collimated, as at a TR neck.
      const sampleDisp = isLa ? tmp.dispersion * dispW : Math.min(0.08, tmp.dispersion) * dispW;
      const sampleMix = (tmp.mixingWidthMps ?? 0) * dispW;
      if (plumeBlend > 0 && !isPocketPisa && speedSq > 1e-6) {
        const eW = speedSq * sampleW;
        accW += eW;
        accVx += eW * wx;
        accVy += eW * wy;
        accVz += eW * wz;
        accDisp += eW * sampleDisp;
        accMix += eW * sampleMix;
        accMaxSpeed = Math.max(accMaxSpeed, Math.sqrt(speedSq));
      }
      if (speedSq > bestSpeedSq) {
        bestSpeedSq = speedSq;
        bestVx = wx;
        bestVy = wy;
        bestVz = wz;
        bestDisp = sampleDisp;
        bestMix = sampleMix;
        bestHas = true;
      }
    }
  }
  if (plumeBlend > 0 && accW > 0) {
    const invW = 1 / accW;
    const avgVx = accVx * invW;
    const avgVy = accVy * invW;
    const avgVz = accVz * invW;
    const meanSpeed = Math.hypot(avgVx, avgVy, avgVz);
    const sliceSpread = Math.max(0, accMaxSpeed - meanSpeed);
    const avgDisp = Math.min(1, accDisp * invW + 0.18 * (sliceSpread / Math.max(0.2, accMaxSpeed)));
    const avgMix = accMix * invW;
    const b = bestHas ? plumeBlend : 1;
    fs.vx = bestVx * (1 - b) + avgVx * b;
    fs.vy = bestVy * (1 - b) + avgVy * b;
    fs.vz = bestVz * (1 - b) + avgVz * b;
    fs.dispersion = bestDisp * (1 - b) + avgDisp * b;
    const mixVal = bestMix * (1 - b) + avgMix * b;
    fs.mixingWidthMps = mixVal > 0 ? mixVal : undefined;
    fs.present = 1;
  } else if (bestHas) {
    fs.vx = bestVx;
    fs.vy = bestVy;
    fs.vz = bestVz;
    fs.dispersion = bestDisp;
    fs.mixingWidthMps = bestMix > 0 ? bestMix : undefined;
    fs.present = 1;
  }

  // When the circular-equivalent throat misses the slice, a lateral end
  // of the actual slit can still lie inside it. Include that finite-aperture
  // return at the same station as the core. Never sample a tissue gate.
  if (!hasMrOrifice || flow.mrJetDirRad > 0 || Math.abs(dz0) >= 0.8 || d2 >= 3 || inlet <= 0) return;
  const radius = Math.sqrt(mrQ / (100 * mrV * Math.PI));
  const offset = Math.abs(dx0 * hb.nhx + dy0 * hb.nhy + dz0 * hb.nhz);
  if (offset <= radius) return;
  const mv = hp.valves.mitral;
  const dir = mrJetInitialDirection(mitralJetAngle(flow, hp));
  const s = Math.max(0, dz0 / dir.z);
  const dx = dx0 - dir.x * s, dy = dy0 - dir.y * s;
  const h = dx * hb.nhx + dy * hb.nhy;
  const along = mv.uy * hb.nhx - mv.ux * hb.nhy;
  // Closest point on the projected intercommissural axis. Match the
  // half-span in mitralValve and the quadratic term of coaptV(u).
  const span = 0.48 * mv.R;
  const u = Math.max(-span, Math.min(span, (dx * mv.uy - dy * mv.ux - along * h) /
    Math.max(0.05, 1 - along * along)));
  const shoulder = u * u / (span * span);
  const arch = 0.31 * u * u / mv.R;
  const rx = dx - mv.uy * u - mv.ux * arch, ry = dy + mv.ux * u - mv.uy * arch;
  const off = rx * hb.nhx + ry * hb.nhy;
  const dist2 = Math.max(0, rx * rx + ry * ry - off * off);
  const sigma = eStepLv * 0.6;
  // A parabolic slit of area A has peak half-width 3A/(8·span).
  // The unresolved throat contributes in proportion to its width.
  const fraction = Math.min(1, 3 * Math.PI * radius / (8 * span));
  const w = Math.exp(-0.5 * (off * off / (sigma * sigma) + dist2 / (0.17 * 0.17))) *
    (1 - 0.5 * shoulder) * (1 - smoothstep(0.32, 0.8, Math.abs(dz0))) *
    smoothstep(radius, 2 * radius, offset) * inlet * fraction * aperture;
  const current = fs.vx * fs.vx + fs.vy * fs.vy + fs.vz * fs.vz;
  if (w * mrV <= 0.03 || w * w * mrV * mrV <= current) return;
  tmp.vx = tmp.vy = tmp.vz = tmp.dispersion = tmp.mixingWidthMps = tmp.present = 0;
  // A central P2 prolapse fades towards the commissures. Register the
  // projected gate to the same distance from the local free edge.
  const station = dz0 - Math.max(0, hp.zAnn - orig.z) * shoulder;
  const core = Math.max(0, station / dir.z);
  sampleRegurgitantJets(flow, tables, hp, phase, orig.x + dir.x * core, orig.y + dir.y * core, orig.z + station, tmp,
    FLOW_MASK_MR_JET | FLOW_MASK_MR_PISA);
  const speed = w * Math.hypot(tmp.vx, tmp.vy, tmp.vz);
  if (speed * speed <= current) return;
  fs.vx = tmp.vx * w;
  fs.vy = tmp.vy * w;
  fs.vz = tmp.vz * w;
  fs.dispersion = Math.min(0.08, tmp.dispersion);
  fs.mixingWidthMps = Math.hypot(w * (tmp.mixingWidthMps ?? 0), 0.18 * speed);
  fs.present = 1;
}

/**
 * Fundamental-frequency Color Doppler Gaussian-weighted multi-step elevational slice integration for
 * significant systolic TR jets and RV PISA (`flow.trEroCm2 > 0`). Shared by CPU `colorSampler` and
 * GPU `sampleColorFlowBox` so CPU, WebGL2 deferred Doppler, and `reconstructCineColor` stay 1:1
 * identical. Mirrors `integrateMrElevationSlice` with strict right-heart chamber containment
 * (`RvCavity` / `RaCavity`), short-axis guard (`|hb.nhz| <= MR_ELEV_MAX_ABS_NHZ`), zero heap
 * allocations, fast distance/upper-bound pruning, and monotonic off-plane Gaussian fanning decay.
 */
function integrateTrElevationSlice(
  flow: FlowFieldParams,
  tables: BeatTables,
  hp: HeartPose,
  phase: number,
  hx: number,
  hy: number,
  hz: number,
  r: number,
  hb: HeartFrameBeam,
  bloodStructure: Structure.RvCavity | Structure.RaCavity,
  ox: number,
  oy: number,
  oz: number,
  tvAnnZ: number,
  trV: number,
  trQ: number,
  trPisaRMax: number,
  fs: FlowSample,
): void {
  const ux = hx - hp.swingX;
  const dx0 = ux - ox;
  const dy0 = hy - oy;
  const dz0 = hz - oz;
  const d2 = dx0 * dx0 + dy0 * dy0 + dz0 * dz0;
  const isRa = bloodStructure === Structure.RaCavity;

  let zScale = 1;
  if (isRa) {
    const dzAnn = tvAnnZ - hz;
    if (hz > oz + 1.2 || dzAnn >= TR_ELEV_RA_FADE_END_CM || d2 > TR_ELEV_RA_MAX_DIST_SQ) return;
    if (dzAnn > TR_ELEV_RA_FADE_START_CM) {
      const u =
        (dzAnn - TR_ELEV_RA_FADE_START_CM) /
        (TR_ELEV_RA_FADE_END_CM - TR_ELEV_RA_FADE_START_CM);
      zScale = 1 - u * u * (3 - 2 * u);
    }
  } else {
    const coarseBound = trPisaRMax + TR_ELEV_RV_MAX_STEP_CM;
    if (d2 > coarseBound * coarseBound || hz < oz - 1.1 - TR_ELEV_RV_MAX_STEP_CM) return;
  }

  let bestSpeedSq = fs.present ? fs.vx * fs.vx + fs.vy * fs.vy + fs.vz * fs.vz : 0;
  let bestVx = fs.present ? fs.vx : 0;
  let bestVy = fs.present ? fs.vy : 0;
  let bestVz = fs.present ? fs.vz : 0;
  let bestDisp = fs.present ? fs.dispersion : 0;
  let bestMix = fs.present ? (fs.mixingWidthMps ?? 0) : 0;
  let bestHas = fs.present > 0;
  // Smooth transition from peak-preserving pocket/VC aggregation (plumeBlend=0 near TV orifice) to
  // energy-weighted elevation averaging in the RA receiving chamber (plumeBlend=1 past 1.35 cm).
  const dOrig = Math.sqrt(d2);
  const plumeU = isRa ? Math.min(1, Math.max(0, (dOrig - 0.65) / 0.7)) : 0;
  const plumeBlend = plumeU * plumeU * (3 - 2 * plumeU);
  let accW = plumeBlend > 0 && fs.present && bestSpeedSq > 1e-6 ? bestSpeedSq : 0;
  let accVx = accW * fs.vx;
  let accVy = accW * fs.vy;
  let accVz = accW * fs.vz;
  let accDisp = accW * fs.dispersion;
  let accMix = accW * (fs.mixingWidthMps ?? 0);
  let accMaxSpeed = accW > 0 ? Math.sqrt(bestSpeedSq) : 0;
  const w1 = (isRa ? MR_ELEV_LA_W1 : TR_ELEV_RV_W1) * zScale;
  const maxV1 = w1 * trV;
  if (w1 <= 0.01 || (plumeBlend <= 0 && maxV1 * maxV1 <= bestSpeedSq)) return;

  const sliceHalfTr = sliceHalfWidthCm(r);
  const eStep = isRa
    ? Math.min(MR_ELEV_MAX_STEP_CM, MR_ELEV_SLICE_MULT * sliceHalfTr)
    : Math.min(TR_ELEV_RV_MAX_STEP_CM, TR_ELEV_RV_SLICE_MULT * sliceHalfTr);
  const rPocket = Math.max(0.75, flow.tvR * 0.55);
  const rPocketSq = rPocket * rPocket;
  if (!isRa) {
    const tightBound = trPisaRMax + eStep;
    if (d2 > tightBound * tightBound || hz < oz - 1.1 - eStep) return;
  }
  const w2 = (isRa ? MR_ELEV_LA_W2 : TR_ELEV_RV_W2) * zScale;
  const pisaRMaxSq = trPisaRMax * trPisaRMax;
  const pisaK = trQ / (200 * Math.PI);
  const nearDiskSq = 4 * pisaK / trV; // 2 rVc², the transition in sampleTrFlow
  const tmp = MR_ELEV_TMP;

  for (let k = 0; k < 2; k++) {
    const offAbs = k === 0 ? 0.5 * eStep : eStep;
    const w = k === 0 ? w1 : w2;
    if (w <= 0.01) continue;
    const maxV = w * trV;
    if (plumeBlend <= 0 && maxV * maxV <= bestSpeedSq) continue;

    for (let s = -1; s <= 1; s += 2) {
      const off = s * offAbs;
      const ex = ux + hb.nhx * off;
      const ey = hy + hb.nhy * off;
      const ez = hz + hb.nhz * off;
      const dex = ex - ox;
      const dey = ey - oy;
      const dez = ez - oz;
      const inPocket = Math.abs(dez) < 1.1 && dex * dex + dey * dey < rPocketSq;
      let mask: number;
      if (isRa) {
        if (ez > oz && !inPocket) continue;
        mask = inPocket ? FLOW_MASK_TR_JET | FLOW_MASK_TR_PISA : FLOW_MASK_TR_JET;
      } else {
        if (ez <= oz) {
          if (!inPocket) continue;
          mask = FLOW_MASK_TR_JET;
        } else {
          const de2 = dex * dex + dey * dey + dez * dez;
          if (de2 >= pisaRMaxSq) continue;
          // The central convergence disk reaches the full VC velocity.
          const vPisaCap = de2 < nearDiskSq ? maxV : w * pisaK / de2;
          if (vPisaCap * vPisaCap <= bestSpeedSq || vPisaCap <= 0.03 * w) continue;
          mask = FLOW_MASK_TR_PISA;
        }
      }
      tmp.vx = 0;
      tmp.vy = 0;
      tmp.vz = 0;
      tmp.dispersion = 0;
      tmp.mixingWidthMps = 0;
      tmp.present = 0;
      sampleTrFlow(flow, tables, hp, phase, ex, ey, ez, tmp, mask, bloodStructure, trV);
      if (!tmp.present) continue;
      const wx = tmp.vx * w;
      const wy = tmp.vy * w;
      const wz = tmp.vz * w;
      const speedSq = wx * wx + wy * wy + wz * wz;
      const dispW = isRa && !inPocket ? Math.sqrt(w) : w;
      const sampleDisp = tmp.dispersion * dispW;
      const sampleMix = (tmp.mixingWidthMps ?? 0) * dispW;
      if (plumeBlend > 0 && speedSq > 1e-6) {
        const eW = speedSq * w;
        accW += eW;
        accVx += eW * wx;
        accVy += eW * wy;
        accVz += eW * wz;
        accDisp += eW * sampleDisp;
        accMix += eW * sampleMix;
        accMaxSpeed = Math.max(accMaxSpeed, Math.sqrt(speedSq));
      }
      if (speedSq > bestSpeedSq) {
        bestSpeedSq = speedSq;
        bestVx = wx;
        bestVy = wy;
        bestVz = wz;
        bestDisp = sampleDisp;
        bestMix = sampleMix;
        bestHas = true;
      }
    }
  }
  if (plumeBlend > 0 && accW > 0) {
    const invW = 1 / accW;
    const avgVx = accVx * invW;
    const avgVy = accVy * invW;
    const avgVz = accVz * invW;
    const meanSpeed = Math.hypot(avgVx, avgVy, avgVz);
    const sliceSpread = Math.max(0, accMaxSpeed - meanSpeed);
    const avgDisp = Math.min(1, accDisp * invW + 0.16 * (sliceSpread / Math.max(0.2, accMaxSpeed)));
    const avgMix = accMix * invW;
    const b = bestHas ? plumeBlend : 1;
    fs.vx = bestVx * (1 - b) + avgVx * b;
    fs.vy = bestVy * (1 - b) + avgVy * b;
    fs.vz = bestVz * (1 - b) + avgVz * b;
    fs.dispersion = bestDisp * (1 - b) + avgDisp * b;
    fs.mixingWidthMps = bestMix * (1 - b) + avgMix * b;
    fs.present = 1;
  } else if (bestHas) {
    fs.vx = bestVx;
    fs.vy = bestVy;
    fs.vz = bestVz;
    fs.dispersion = bestDisp;
    fs.mixingWidthMps = bestMix;
    fs.present = 1;
  }
}

/**
 * The per-sample colour input of a polar frame for computeColorField: the moving wall's axial velocity where the tissue is
 * myocardium or valve, and the blood's flow at its line's instant (`phaseAt`) gated to the structure it is in. Without
 * blooming (`bloomSamples` 0) tissue carries no flow.
 */
function colorSampler(
  input: ColorSamplingInput,
  phaseAt: (li: number) => number,
  bloomSamples: number,
  fs: FlowSample,
): (idx: number, li: number, si: number, o: ColorVelocitySample) => void {
  const { frame, scene, heart, flow, tables, beam, spec, phase } = input;
  const hp = scene.heartPose;
  const dr = spec.depthCm / spec.samples;
  const hb = new HeartFrameBeam(heart, beam, spec, input.color);
  const clutterCtx = prepareClutterContext(heart, tables, hp, phase, flow.flowPeaks);
  const hasMr =
    flow.mrEroCm2 > 0 &&
    flow.enabled['mr-jet'] !== false &&
    Math.abs(hb.nhz) <= MR_ELEV_MAX_ABS_NHZ;
  const mrOrigin = hasMr ? mitralRegurgitantOrigin(flow, hp) : null;
  const hasMrOrifice = (hp.state.mrEffectiveAreaCm2 ?? 0) > 0;
  const trEro = flow.trEroCm2 ?? 0;
  const hasTr =
    trEro > 0 &&
    flow.enabled['tr-jet'] !== false &&
    flow.trVmaxMps !== null &&
    Math.abs(hb.nhz) <= MR_ELEV_MAX_ABS_NHZ;
  const trOrigin = hasTr ? trRegurgitantOrigin(flow, hp) : null;
  const trOx = trOrigin ? trOrigin.x : 0;
  const trOy = trOrigin ? trOrigin.y : 0;
  const tvAnnZ = trOrigin ? trOrigin.annZ : 0;
  const trOz = trOrigin ? trOrigin.z : 0;
  let cachedLi = -1;
  let cachedPhase = phase;
  let cachedMrActive = false;
  let cachedMrQ = 0;
  let cachedMrV = 0;
  let cachedMrPisaRMax = 0;
  let cachedTrActive = false;
  let cachedTrV = 0;
  let cachedTrQ = 0;
  let cachedTrPisaRMax = 0;
  return (idx, li, si, o) => {
    if (li !== cachedLi) {
      cachedLi = li;
      cachedPhase = phaseAt(li);
      cachedMrQ = hasMr ? sampleTable(tables.mrFlowMlps, cachedPhase) : 0;
      cachedMrActive = hasMr && cachedMrQ > 1;
      if (cachedMrActive) {
        cachedMrV = Math.max(1e-3, sampleTable(tables.mrVelocityMps, cachedPhase));
        cachedMrPisaRMax = Math.min(2.6, Math.max(1.8, Math.sqrt(cachedMrQ / (2 * Math.PI * 30)) * 1.9));
      } else {
        cachedMrV = 0;
        cachedMrPisaRMax = 0;
      }
      cachedTrV = hasTr ? sampleTable(tables.trVelocityMps, cachedPhase) : 0;
      cachedTrActive = hasTr && cachedTrV > 0.02 * (flow.trVmaxMps ?? 0);
      if (cachedTrActive) {
        cachedTrQ = cachedTrV * 100 * trEro;
        cachedTrPisaRMax = Math.min(2.4, Math.max(1.6, Math.sqrt(cachedTrQ / (2 * Math.PI * 30)) * 1.9));
      } else {
        cachedTrQ = 0;
        cachedTrPisaRMax = 0;
      }
    }
    hb.line(li);
    const r = (si + 0.5) * dr;
    const hx = hb.ox + hb.dx * r;
    const hy = hb.oy + hb.dy * r;
    const hz = hb.oz + hb.dz * r;
    const tId = frame.tissue[idx]!;
    if (tId === Tissue.Myocardium || tId === Tissue.Valve) {
      o.vWall = sampleClutterAxialVelocity(
        clutterCtx,
        heart,
        hx,
        hy,
        hz,
        tId,
        frame.structure[idx] ?? -1,
        hb.ax,
        hb.ay,
        hb.az,
      );
      if (bloomSamples === 0) {
        o.present = 0;
        return;
      }
    }
    const bloodStructure = tId === Tissue.Blood ? frame.structure[idx] : undefined;
    sampleFlow(flow, tables, hp, cachedPhase, hx, hy, hz, fs, bloodStructure);
    if (
      cachedMrActive &&
      (bloodStructure === Structure.LvCavity || bloodStructure === Structure.LaCavity)
    ) {
      integrateMrElevationSlice(
        flow,
        tables,
        hp,
        cachedPhase,
        hx,
        hy,
        hz,
        r,
        hb,
        bloodStructure,
        mrOrigin!,
        hasMrOrifice,
        cachedMrQ,
        cachedMrV,
        cachedMrPisaRMax,
        fs,
      );
    } else if (
      cachedTrActive &&
      (bloodStructure === Structure.RvCavity || bloodStructure === Structure.RaCavity)
    ) {
      integrateTrElevationSlice(
        flow,
        tables,
        hp,
        cachedPhase,
        hx,
        hy,
        hz,
        r,
        hb,
        bloodStructure,
        trOx,
        trOy,
        trOz,
        tvAnnZ,
        cachedTrV,
        cachedTrQ,
        cachedTrPisaRMax,
        fs,
      );
    }
    const vAxial = -(fs.vx * hb.ax + fs.vy * hb.ay + fs.vz * hb.az); // + = toward the transducer
    const vSq = fs.vx * fs.vx + fs.vy * fs.vy + fs.vz * fs.vz;
    o.v = vAxial;
    o.disp = fs.dispersion;
    o.mixingWidthMps = fs.mixingWidthMps ?? 0;
    o.vPerp = Math.sqrt(Math.max(0, vSq - vAxial * vAxial));
    o.present = fs.present;
  };
}

/**
 * Sample only the polar ROI box into a compact RGBA float buffer `[vAxial, sigmaVMps, present, vWall]` for the GPU
 * deferred Doppler, each line at its sweep instant (`phases[li − liMin]`). Without blooming, tissue carries no flow, only
 * its wall velocity. `disp` and `vPerp`, when given, keep the dispersion and the cross-beam speed a CPU estimate of the
 * same box reads (the backend comparison).
 */
export function sampleColorFlowBox(
  input: ColorSamplingInput,
  box: { liMin: number; liMax: number; siMin: number; siMax: number },
  bloomSamples: number,
  phases: Float64Array,
  out: Float32Array,
  fs: FlowSample = { vx: 0, vy: 0, vz: 0, dispersion: 0, present: 0 },
  extra?: { disp: Float32Array; vPerp: Float32Array; mixingWidth?: Float32Array },
): void {
  const { frame, scene, heart, flow, tables, beam, spec, phase } = input;
  const { liMin, liMax, siMin, siMax } = box;
  const { samples, lines, depthCm } = spec;
  const dr = depthCm / samples;
  const hp = scene.heartPose;
  const boxW = siMax - siMin + 1;
  const hb = new HeartFrameBeam(heart, beam, spec, input.color);
  const tissue = frame.tissue;
  const structure = frame.structure;
  const hasTissueMap = tissue.length === lines * samples;
  const filterByBlood = bloomSamples === 0 && hasTissueMap;
  const clutterCtx = prepareClutterContext(heart, tables, hp, phase, flow.flowPeaks);
  const hasMr =
    flow.mrEroCm2 > 0 &&
    flow.enabled['mr-jet'] !== false &&
    Math.abs(hb.nhz) <= MR_ELEV_MAX_ABS_NHZ;
  const mrOrigin = hasMr ? mitralRegurgitantOrigin(flow, hp) : null;
  const hasMrOrifice = (hp.state.mrEffectiveAreaCm2 ?? 0) > 0;
  const trEro = flow.trEroCm2 ?? 0;
  const hasTr =
    trEro > 0 &&
    flow.enabled['tr-jet'] !== false &&
    flow.trVmaxMps !== null &&
    Math.abs(hb.nhz) <= MR_ELEV_MAX_ABS_NHZ;
  const trOrigin = hasTr ? trRegurgitantOrigin(flow, hp) : null;
  const trOx = trOrigin ? trOrigin.x : 0;
  const trOy = trOrigin ? trOrigin.y : 0;
  const tvAnnZ = trOrigin ? trOrigin.annZ : 0;
  const trOz = trOrigin ? trOrigin.z : 0;

  for (let li = liMin; li <= liMax; li++) {
    const phaseLi = phases[li - liMin]!;
    const mrQ = hasMr ? sampleTable(tables.mrFlowMlps, phaseLi) : 0;
    const mrLineActive = hasMr && mrQ > 1;
    const mrV = mrLineActive ? Math.max(1e-3, sampleTable(tables.mrVelocityMps, phaseLi)) : 0;
    const mrPisaRMax = mrLineActive
      ? Math.min(2.6, Math.max(1.8, Math.sqrt(mrQ / (2 * Math.PI * 30)) * 1.9))
      : 0;
    const trV = hasTr ? sampleTable(tables.trVelocityMps, phaseLi) : 0;
    const trLineActive = hasTr && trV > 0.02 * (flow.trVmaxMps ?? 0);
    const trQ = trLineActive ? trV * 100 * trEro : 0;
    const trPisaRMax = trLineActive
      ? Math.min(2.4, Math.max(1.6, Math.sqrt(trQ / (2 * Math.PI * 30)) * 1.9))
      : 0;
    hb.line(li);
    const rowOff = (li - liMin) * boxW;
    const polarRow = li * samples;
    for (let si = siMin; si <= siMax; si++) {
      const g = rowOff + (si - siMin);
      const o = g * 4;
      const pIdx = polarRow + si;
      const tId = hasTissueMap ? tissue[pIdx]! : Tissue.Blood;
      const isClutterTissue = tId === Tissue.Myocardium || tId === Tissue.Valve;
      const r = (si + 0.5) * dr;
      const hx = hb.ox + hb.dx * r;
      const hy = hb.oy + hb.dy * r;
      const hz = hb.oz + hb.dz * r;
      out[o] = 0;
      out[o + 1] = 0;
      out[o + 2] = 0;
      if (extra) {
        extra.disp[g] = 0;
        extra.vPerp[g] = 0;
        if (extra.mixingWidth) extra.mixingWidth[g] = 0;
      }
      if (!(filterByBlood && tId !== Tissue.Blood)) {
        const bloodStructure = tId === Tissue.Blood ? structure[pIdx] : undefined;
        sampleFlow(flow, tables, hp, phaseLi, hx, hy, hz, fs, bloodStructure);
        if (
          mrLineActive &&
          (bloodStructure === Structure.LvCavity || bloodStructure === Structure.LaCavity)
        ) {
          integrateMrElevationSlice(
            flow,
            tables,
            hp,
            phaseLi,
            hx,
            hy,
            hz,
            r,
            hb,
            bloodStructure,
            mrOrigin!,
            hasMrOrifice,
            mrQ,
            mrV,
            mrPisaRMax,
            fs,
          );
        } else if (
          trLineActive &&
          (bloodStructure === Structure.RvCavity || bloodStructure === Structure.RaCavity)
        ) {
          integrateTrElevationSlice(
            flow,
            tables,
            hp,
            phaseLi,
            hx,
            hy,
            hz,
            r,
            hb,
            bloodStructure,
            trOx,
            trOy,
            trOz,
            tvAnnZ,
            trV,
            trQ,
            trPisaRMax,
            fs,
          );
        }
        if (fs.present) {
          const vAxial = -(fs.vx * hb.ax + fs.vy * hb.ay + fs.vz * hb.az);
          const vSq = fs.vx * fs.vx + fs.vy * fs.vy + fs.vz * fs.vz;
          const vPerp = Math.sqrt(Math.max(0, vSq - vAxial * vAxial));
          out[o] = vAxial;
          out[o + 1] = colorGateWidthMps(vAxial, fs.dispersion, vPerp, r, fs.mixingWidthMps);
          out[o + 2] = 1;
          if (extra) {
            extra.disp[g] = fs.dispersion;
            extra.vPerp[g] = vPerp;
            if (extra.mixingWidth) extra.mixingWidth[g] = fs.mixingWidthMps ?? 0;
          }
        }
      }
      out[o + 3] = isClutterTissue
        ? sampleClutterAxialVelocity(
            clutterCtx,
            heart,
            hx,
            hy,
            hz,
            tId,
            structure[pIdx] ?? -1,
            hb.ax,
            hb.ay,
            hb.az,
          )
        : 0;
    }
  }
}

/**
 * Owns the double-buffered Color Doppler polar field (CPU path) and the sparse ROI-box raw flow
 * sampler for the independent GPU deferred Doppler shading pipeline, including full acquired-frame
 * cadence (matching `cadenceHz`, which already accounts for Color packets), acquisition
 * invalidation keys, the freeze of the GPU field on screen, and lazy frozen-cine reconstruction
 * from each frame's own beat.
 */
export class ColorFieldDriver {
  /** The two colour field buffers: each update writes the one that does not hold `prev` (decision 56). */
  private buffers: [ColorField, ColorField] | null = null;
  /**
   * Field of the latest colour update: the composite, the cine and the GPU present pass show it, and the next update
   * blends it (persistence). Null until the first update after a polar spec or modality change.
   */
  private prev: ColorField | null = null;
  private acquisitionKey = '';
  private gpuGeometryKey = '';
  private gpuSettingsKey = '';
  private _version = 0;
  private _lastTimeS = NaN;
  private flowSample: FlowSample = { vx: 0, vy: 0, vz: 0, dispersion: 0, present: 0 };
  private rawFlowBox = new Float32Array(0);
  private rawFlowHasNeighbors = false;
  private cineTransScratch = new Float32Array(0);
  private linePhase = new Float64Array(0);

  /** The per-line phases of the box for this update (the frame's phase on every line without a sweep). */
  private phasesFor(phase: number, liMin: number, liMax: number, sweepS: number | undefined, rrS: number, color: ColorSettings): Float64Array {
    const n = Math.max(0, liMax - liMin + 1);
    if (this.linePhase.length < n) this.linePhase = new Float64Array(n);
    linePhases(phase, liMin, liMax, sweepS, rrS, this.linePhase, color);
    return this.linePhase;
  }

  get current(): ColorField | null {
    return this.prev;
  }

  get version(): number {
    return this._version;
  }

  get lastTimeS(): number {
    return this._lastTimeS;
  }

  resize(sampleCount: number): void {
    this.buffers = [allocColorField(sampleCount), allocColorField(sampleCount)];
    this.prev = null;
    this._lastTimeS = NaN;
    this.gpuGeometryKey = '';
    this.gpuSettingsKey = '';
    this.rawFlowHasNeighbors = false;
  }

  resetHistory(): void {
    this.prev = null;
    this.gpuGeometryKey = '';
    this.gpuSettingsKey = '';
    this.rawFlowHasNeighbors = false;
  }

  /** Build the per-geometry key (probe, ROI box, fundamental frequency, polar grid) for GPU raw-flow reuse. */
  private geometryKey(ctx: ColorUpdateContext): string {
    return colorGeometryKey(
      ctx.probe,
      ctx.color,
      ctx.scene.physics.frequencyMHz,
      ctx.scene.physics.harmonics,
      ctx.modelVersion,
      ctx.spec,
    );
  }

  /**
   * Build the Doppler acquisition-only settings key (excludes presentation-only toggles like `showVariance`), with the
   * signal power the field is formed at.
   */
  static settingsKey(c: ColorSettings, signalPower = 1): string {
    return colorAcquisitionKey(c, signalPower);
  }

  /**
   * Independent GPU Deferred Doppler step: samples only the sparse ROI box hemodynamic flow on CPU
   * and delegates shadow rejection, gain blooming, 8-pulse Kasai packet autocorrelation, regression
   * wall filtering, 3×3 resolution-cell averaging, Nyquist aliasing, and circular phasor persistence
   * to the GPU deferred Doppler passes against the resident Polar G-Buffer.
   */
  stepDeferredGpu(ctx: ColorUpdateContext, gpu: Webgl2Renderer): boolean {
    const gKey = this.geometryKey(ctx);
    const sKey = ColorFieldDriver.settingsKey(ctx.color, ctx.signalPower);
    const geometryChanged = gKey !== this.gpuGeometryKey;
    const settingsChanged = sKey !== this.gpuSettingsKey;
    if (geometryChanged) this.gpuGeometryKey = gKey;
    this.gpuSettingsKey = sKey;

    const colorElapsed = Number.isFinite(this._lastTimeS)
      ? ctx.timeS - this._lastTimeS
      : ctx.frameIntervalS;
    this._lastTimeS = ctx.timeS;
    const effPersist = persistenceOverTime(
      ctx.color.persistence,
      colorElapsed,
      ctx.frameIntervalS,
    );

    const box = computeDopplerBoxBounds(ctx.spec, ctx.color);
    const bloomSamples = colorBloomSamples(ctx.color.gainDb);
    let rawFlowBox: Float32Array | undefined;
    if (!box.empty) {
      const needed = box.boxW * box.boxH * 4;
      if (this.rawFlowBox.length < needed) this.rawFlowBox = new Float32Array(needed);
      rawFlowBox =
        this.rawFlowBox.length === needed ? this.rawFlowBox : this.rawFlowBox.subarray(0, needed);
      this.sampleRawFlowBox(ctx, box.liMin, box.liMax, box.siMin, box.siMax, bloomSamples, rawFlowBox);
      this.rawFlowHasNeighbors = bloomSamples > 0;
    }

    const req: DeferredDopplerRequest = {
      spec: ctx.spec,
      settings: { ...ctx.color, persistence: effPersist },
      frequencyMHz: ctx.frequencyMHz,
      harmonics: ctx.harmonics,
      signalPower: ctx.signalPower ?? 1,
      rawFlowBox,
      estimate: { realization: this._version, seed: ctx.seed },
      resetHistory: geometryChanged || settingsChanged,
    };
    const ok = gpu.shadeDoppler(req);
    if (ok) this._version++;
    return ok;
  }

  /**
   * Re-shade Doppler immediately against the GPU-resident Polar G-Buffer when Doppler-only console
   * controls change between B-mode frames — zero B-mode anatomical passes executed.
   */
  reshadeDeferredGpu(ctx: ColorUpdateContext, gpu: Webgl2Renderer): boolean {
    const sKey = ColorFieldDriver.settingsKey(ctx.color, ctx.signalPower);
    if (sKey === this.gpuSettingsKey) return false;
    const gKey = this.geometryKey(ctx);
    const geometryChanged = gKey !== this.gpuGeometryKey;
    this.gpuGeometryKey = gKey;
    this.gpuSettingsKey = sKey;

    const box = computeDopplerBoxBounds(ctx.spec, ctx.color);
    const bloomSamples = colorBloomSamples(ctx.color.gainDb);
    const needBloomNeighbors = bloomSamples > 0 && !this.rawFlowHasNeighbors;
    let rawFlowBox: Float32Array | undefined;
    if (geometryChanged || needBloomNeighbors || !gpu.canReshadeDoppler) {
      if (!box.empty) {
        const needed = box.boxW * box.boxH * 4;
        if (this.rawFlowBox.length < needed) this.rawFlowBox = new Float32Array(needed);
        rawFlowBox =
          this.rawFlowBox.length === needed ? this.rawFlowBox : this.rawFlowBox.subarray(0, needed);
        this.sampleRawFlowBox(ctx, box.liMin, box.liMax, box.siMin, box.siMax, bloomSamples, rawFlowBox);
        this.rawFlowHasNeighbors = bloomSamples > 0;
      }
    }

    const ok = gpu.shadeDoppler({
      spec: ctx.spec,
      settings: { ...ctx.color, persistence: 0 },
      frequencyMHz: ctx.frequencyMHz,
      harmonics: ctx.harmonics,
      signalPower: ctx.signalPower ?? 1,
      rawFlowBox,
      estimate: { realization: this._version, seed: ctx.seed },
      resetHistory: true,
    });
    if (ok) this._version++;
    return ok;
  }

  /** Sample only the polar ROI box (sampleColorFlowBox), each line at its sweep instant. */
  private sampleRawFlowBox(
    ctx: ColorUpdateContext,
    liMin: number,
    liMax: number,
    siMin: number,
    siMax: number,
    bloomSamples: number,
    out: Float32Array,
  ): void {
    const phases = this.phasesFor(ctx.phase, liMin, liMax, ctx.sweepS, ctx.tables.rrS, ctx.color);
    sampleColorFlowBox(ctx, { liMin, liMax, siMin, siMax }, bloomSamples, phases, out, this.flowSample);
  }

  /**
   * Decode the archived GPU colour, or the live ROI when freezing directly on the most recent acquisition.
   * A newer acquisition setting or an invalid GPU buffer cannot provide that frame's colour.
   */
  readbackDeferredGpu(cf: CineFrame, gpu: Webgl2Renderer, archived = false): boolean {
    const a = cf.acquisition;
    const c = a.color;
    const physics = cf.scene.physics;
    // the field on the GPU is the frame's only if it was shaded at the frame's own signal power too
    const shadedForFrame =
      this.gpuSettingsKey === ColorFieldDriver.settingsKey(c, colorSignalPowerGain(a)) &&
      this.gpuGeometryKey ===
        colorGeometryKey(a.probe, c, physics.frequencyMHz, physics.harmonics, a.modelVersion, cf.spec);
    if (!archived && !shadedForFrame) return false;
    const n = cf.spec.lines * cf.spec.samples;
    const vel = new Float32Array(n);
    const variance = new Float32Array(n);
    const power = new Float32Array(n);
    if (!gpu.readbackDopplerBox(cf.spec, c.scaleMps, c.baselineShiftMps, vel, variance, power,
      archived ? cf.frameId : undefined))
      return false;
    cf.colorVel = vel;
    cf.colorVar = variance;
    cf.colorPower = power;
    return true;
  }

  /**
   * Lazily reconstruct CPU Color Doppler buffers for a frozen cine frame that was captured on the
   * zero-readback GPU deferred path, caching the result directly on the CineFrame. The flow is sampled from the frame's
   * own beat (`cf.tables`, `cf.flow`, `cf.scene.heart`), never the live one.
   */
  reconstructCineColor(cf: CineFrame, seed: number): void {
    if (cf.colorVel || !cf.colorTissue || !cf.colorTransCode) return;
    const { spec, beam, scene, phase, flow, tables } = cf;
    const heart = scene.heart;
    const n = spec.lines * spec.samples;
    if (this.cineTransScratch.length !== n) this.cineTransScratch = new Float32Array(n);
    const trans = this.cineTransScratch;
    const codes = cf.colorTransCode;
    for (let i = 0; i < n; i++) trans[i] = TRANS_DECODE[codes[i]!]!;

    const syntheticFrame: PolarFrame = {
      spec,
      amplitude: trans,
      transmission: trans,
      dopplerTransmission: trans,
      structure: cf.structure,
      tissue: cf.colorTissue,
      segment: cf.segment,
    };
    const out = allocColorField(n);
    const bloomSamples = colorBloomSamples(cf.acquisition.color.gainDb);
    // the frame's own sweep, from the console it was acquired with
    const cineBox = computeDopplerBoxBounds(spec, cf.acquisition.color);
    const cinePhases = this.phasesFor(
      phase,
      cineBox.liMin,
      cineBox.liMax,
      colorFrameTimeS(cf.acquisition.settings, cf.acquisition.color),
      tables.rrS,
      cf.acquisition.color,
    );
    const phaseAt = (li: number): number =>
      li >= cineBox.liMin && li <= cineBox.liMax ? cinePhases[li - cineBox.liMin]! : phase;
    computeColorField(
      syntheticFrame,
      { ...cf.acquisition.color, persistence: 0 },
      null,
      colorSampler(
        { frame: syntheticFrame, scene, heart, flow, tables, beam, spec, phase, color: cf.acquisition.color },
        phaseAt,
        bloomSamples,
        this.flowSample,
      ),
      out,
      {
        frequencyMHz: cf.acquisition.settings.frequencyMHz,
        harmonics: cf.acquisition.settings.harmonics,
        // the power the frame was acquired at, not the live console's
        signalPower: colorSignalPowerGain(cf.acquisition),
      },
      { realization: cf.colorRealization ?? cf.frameId, seed },
    );
    cf.colorVel = out.vel;
    cf.colorVar = out.variance;
    cf.colorPower = out.power;
  }

  /** Step Color Doppler for one acquired Color frame (CPU fallback path). */
  step(ctx: ColorUpdateContext): {
    vel: Float32Array | null;
    variance: Float32Array | null;
    power: Float32Array | null;
  } {
    const colorKey = colorCpuAcquisitionKey(
      ctx.probe,
      ctx.color,
      ctx.scene.physics.frequencyMHz,
      ctx.scene.physics.harmonics,
      ctx.modelVersion,
      ctx.spec,
      ctx.signalPower,
    );
    if (colorKey !== this.acquisitionKey) {
      this.prev = null;
      this.acquisitionKey = colorKey;
    }
    // Acquisition cadence already accounts for Color Doppler packets (`cadenceHz`): update every acquired frame.
    this.compute(ctx);
    return this.prev
      ? { vel: this.prev.vel, variance: this.prev.variance, power: this.prev.power }
      : { vel: null, variance: null, power: null };
  }

  private compute(ctx: ColorUpdateContext): void {
    const { spec, tables, phase } = ctx;
    // write into the buffer that does not hold the previous field, which persistence blends
    const [a, b] = this.buffers!;
    const out = this.prev === a ? b : a;
    // persistence decays over the acquired Color frame interval (decision 94)
    const colorElapsed = Number.isFinite(this._lastTimeS)
      ? ctx.timeS - this._lastTimeS
      : ctx.frameIntervalS;
    this._lastTimeS = ctx.timeS;
    const bloomSamples = colorBloomSamples(ctx.color.gainDb);
    const box = computeDopplerBoxBounds(spec, ctx.color);
    const phases = this.phasesFor(phase, box.liMin, box.liMax, ctx.sweepS, tables.rrS, ctx.color);
    const phaseAt = (li: number): number =>
      li >= box.liMin && li <= box.liMax ? phases[li - box.liMin]! : phase;
    computeColorField(
      ctx.frame,
      {
        ...ctx.color,
        persistence: persistenceOverTime(
          ctx.color.persistence,
          colorElapsed,
          ctx.frameIntervalS,
        ),
      },
      this.prev,
      colorSampler(ctx, phaseAt, bloomSamples, this.flowSample),
      out,
      { frequencyMHz: ctx.frequencyMHz, harmonics: ctx.harmonics, signalPower: ctx.signalPower ?? 1 },
      // every update is a new estimate from new echoes (decision 116)
      { realization: this._version, seed: ctx.seed },
    );
    this.prev = out;
    this._version++;
  }
}
