import { pleuralRayWeight } from '../acoustic/pleuralBoundary';
import type { BeamFrame } from '@/simulator/probe/pose';
import type { PolarFrameSpec, Scene } from '../types';
import { Structure, Tissue } from '@/simulator/anatomy/tissue';
import { latticeNoise3 } from '@/core/noise';
import { smoothstep } from '@/core/vec3';
import type { LineKernels } from '../acoustic/psf';
import {
  atrialMyoShadowGain,
  ATTEN_NP_PER_DB,
  BEAM_ATTEN_MAX_LINES,
  BEAM_ATTEN_MIN_ARC_CM,
  beamAttenWindowLines,
  beamHalfWidthCm,
  COMPOUND_STEER_RAD,
  FOCUS_HALF_APERTURE_MM,
  CLUTTER_AMP,
  CLUTTER_BASE,
  CLUTTER_DECAY_CM,
  CLUTTER_FUND_NEAR_SCALE,
  CLUTTER_THI_NEAR_SCALE,
  chestWallDiffuseHaze,
  chestWallMultiples,
  CLUTTER_MAX_CM,
  CLUTTER_MOD_DEPTH_FREQ,
  CLUTTER_MOD_FREQ,
  CLUTTER_MOD_LINE_FREQ,
  CLUTTER_WIN_ANGLE_FREQ,
  CLUTTER_WIN_OFFSET_Z,
  CLUTTER_WIN_ORIGIN_FREQ,
  windowClutterMod,
  chestWallNearEnvelope,
  contactCoupling,
  effusionEnhanceCap,
  GRAIN_THRESHOLD,
  harmonicEchoGain,
  lungClutterDecay,
  lvBloodEnhanceGain,
  lvLongitudinalGain,
  mineralAttenNp,
  mineralRayWeight,
  periBloodEnhanceGain,
  retroAtrialGain,
  pleuralBloodEnhanceGain,
  refractionEdgeLossNp,
  REFRACT_COMP_SUPPRESS,
  TX_APERTURE_SPREAD,
  REFRACT_DECAY_NP_PER_CM,
  REFRACT_MAX_TOTAL_NP,
  SOFT_TISSUE_ATTEN_DB,
  steeringGain,
  TRANSMISSION_FLOOR,
} from '../acoustic/acoustics';

export interface LineContext {
  scene: Scene;
  beam: BeamFrame;
  spec: PolarFrameSpec;
  dr: number;
  fAtten: number;
  seed: number;
  harm: boolean;
  clutter: number;
  /** B-mode echo of superficial reflectors, in the PSF scratch buffer until beamMarch. */
  wallSource: Float32Array;
  windowAttenuation: number;
  contact: number;
  fwdH: { x: number; y: number; z: number };
  latH: { x: number; y: number; z: number };
  nrmH: { x: number; y: number; z: number };
  /** Lattice shift of the flowing blood's scatterers in this frame (decision 163). */
  bloodShift: number;
  /** Real and imaginary residual modes for each look, shared by every ray. */
  speckleClock: Float32Array;
  /** Lattice shift of the smoke's swirl at this frame's simulated time (acoustics.ts secShiftCells). */
  secShift: number;
  /** Multi-angle spatial compounding strength (0..1). */
  spatialCompound: number;
  /** Hemodynamic LA/LAA spontaneous echo contrast intensity (0..1), dispersed by the shear of the flows now. */
  secLa: number;
  /** Hemodynamic LV mid-apical spontaneous echo contrast intensity (0..1), dispersed by the shear of the flows now. */
  secLv: number;
  /** Mitral inflow shear (0..1) that clears the smoke about the inflow (acoustics.ts secNow). */
  secShear: number;
  /** π·w/λ of the elements at the transmit and receive frequencies (acoustics.ts steeringGain). */
  steerKTx: number;
  steerKRx: number;
  latA: Uint8Array;
  latB: Uint8Array;
  latC: Uint8Array;
  /** Set only for an M-mode line (decision 84). */
  line: {
    kernels: LineKernels;
    quadrature?: 5 | 9;
    /** Optional CMM pencil transmission at the fundamental, independent of the grayscale band. */
    dopplerTransmission?: Float32Array;
    /** Lateral tricuspid insertion resolved across the apical aperture. */
    lateralHinge?: { depthCm: number; occupancy: number };
    /** Beam axes (along, across in the scan plane, elevation) in torso and heart coordinates, 3 × 3 flattened. */
    torsoAxes: number[];
    heartAxes: number[];
    /** Lattice offset of flowing blood for this pulse: its speckle does not persist from one pulse to the next. */
    bloodCells: number;
    sigma: Float32Array;
    across: Float32Array;
    elevation: Float32Array;
    along: Float32Array;
    grainScale: Float32Array;
    grainCells: Float32Array;
  } | null;
}

/** 1D angular intercostal acoustic-window multipath factor (constant along r, unit mean; mirrors GLSL `windowClutterAt`). */
export function windowClutterAt(ctx: LineContext, li: number): number {
  const { beam, spec } = ctx;
  const theta = -0.5 * spec.sectorRad + (spec.sectorRad * (li + 0.5)) / Math.max(1, spec.lines);
  const n = latticeNoise3(
    beam.origin.x * CLUTTER_WIN_ORIGIN_FREQ + theta * CLUTTER_WIN_ANGLE_FREQ,
    (beam.origin.y + beam.origin.z) * CLUTTER_WIN_ORIGIN_FREQ,
    CLUTTER_WIN_OFFSET_Z,
    ctx.latA,
  );
  return windowClutterMod(n);
}

/** Linear interpolation on the centres of the source bins at 1/order of the arrival range. */
function wallEchoAt(source: Float32Array, base: number, si: number, order: number): number {
  const x = (si + 0.5) / order - 0.5;
  const k = Math.floor(x);
  return source[base + k]! * (1 - (x - k)) + source[base + k + 1]! * (x - k);
}

/** Resolved face–wall multiples are coherent across compounding looks. */
export function chestWallReverbAt(ctx: LineContext, li: number, si: number, r: number): number {
  if (si < 2 || r >= CLUTTER_MAX_CM) return 0;
  const base = li * ctx.spec.samples;
  const second = wallEchoAt(ctx.wallSource, base, si, 2);
  const third = wallEchoAt(ctx.wallSource, base, si, 3);
  if (second === 0 && third === 0) return 0;
  return chestWallMultiples(r, ctx.harm ? 1 : 0, second, third) * windowClutterAt(ctx, li) * ctx.clutter;
}

/** Unresolved chest-wall reverberation at the source, before depth-dependent path loss.
 * The single-line M-mode tracer retains its own calibrated near-field envelope. */
export function chestWallClutter(ctx: LineContext, li: number, r: number): number {
  const { beam } = ctx;
  const ox = beam.origin.x,
    oy = beam.origin.y,
    oz = beam.origin.z;
  let cm = 0;
  if (r < CLUTTER_MAX_CM)
    cm =
      (ctx.line
        ? chestWallNearEnvelope(r, ctx.scene.thorax.chestWall, ctx.harm ? 1 : 0)
        : smoothstep(0, CLUTTER_DECAY_CM, CLUTTER_MAX_CM - r) * Math.exp(-r / CLUTTER_DECAY_CM) *
          (ctx.harm ? CLUTTER_THI_NEAR_SCALE : CLUTTER_FUND_NEAR_SCALE)) *
      (CLUTTER_BASE +
        CLUTTER_AMP *
          latticeNoise3(
            ox * CLUTTER_MOD_FREQ + li * CLUTTER_MOD_LINE_FREQ,
            oy * CLUTTER_MOD_FREQ + oz * CLUTTER_MOD_FREQ,
            r * CLUTTER_MOD_DEPTH_FREQ,
            ctx.latC,
          ));
  cm += chestWallDiffuseHaze(r, ctx.scene.thorax.chestWall, ctx.harm ? 1 : 0);
  return cm * windowClutterAt(ctx, li) * ctx.clutter;
}

/**
 * The loss the chest wall's reverberation carries to a sample (decision 312): the wall's own loss, at most the soft-tissue
 * one, until the line reaches the heart (`wall` < 0), and past the heart's surface the soft-tissue loss times what it had
 * there over the soft-tissue loss there (`wall`).
 */
export function clutterLoss(transmission: number, soft: number, wall: number): number {
  return wall < 0 ? Math.min(transmission, soft) : soft * wall;
}

/** Cache the finite set of aperture shapes. P and B use the same Gaussian on the GPU. */
export const pleuralWeights = Array.from({ length: BEAM_ATTEN_MAX_LINES + 1 }, (_, half) =>
  Float64Array.from({ length: half + 1 }, (_, offset) => pleuralRayWeight(offset, half)));

/** Beam attenuation window half-width (lines) at depth `r`, widened by spatial compounding (mirrors GLSL_BEAM_WINDOW_FN). */
export function beamWindowHalfLines(
  r: number,
  focusCm: number,
  dTheta: number,
  spatialCompound = 0,
): number {
  const baseK = beamAttenWindowLines(r, focusCm, dTheta);
  return spatialCompound > 0
    ? Math.min(BEAM_ATTEN_MAX_LINES, Math.floor(baseK * (1 + 0.55 * spatialCompound) + 0.5))
    : baseK;
}

/**
 * Focus-bounded mineral shadow aperture radius (lines) at depth `r` (mirrors GLSL `mineralApertureRadius`).
 * Beyond the focal zone (`r > focusCm`), a calcific shadow propagates along diverging radial rays rather
 * than re-averaging across the expanding far-field transmit beam width: clamp the physical half-width to
 * the focal waist `beamHalfWidthCm(Math.min(r, focusCm), focusCm)` divided by the local arc `r * dTheta`
 * (floored at 1 line for smooth, non-aliased penumbra ramps and bounded above by `K`).
 */
export function mineralApertureRadius(
  r: number,
  focusCm: number,
  dTheta: number,
  kLines: number,
): number {
  const halfCm = beamHalfWidthCm(Math.min(r, focusCm), focusCm);
  const cap = halfCm / Math.max(BEAM_ATTEN_MIN_ARC_CM, r * dTheta);
  return Math.max(1, Math.min(kLines, cap));
}

/** Two half-depth integrals on an oblique in-plane path to the same cardiac scatterer. */
function obliqueTransmission(
  tr: Float32Array, tissue: Uint8Array, samples: number, lines: number,
  si: number, nearLine: number, farLine: number, central: number,
): number {
  if (nearLine < 0 || nearLine >= lines || farLine < 0 || farLine >= lines) return central;
  const mid = si >> 1;
  const nearMid = nearLine * samples + mid;
  const farMid = farLine * samples + mid;
  const farEnd = farLine * samples + si;
  if (tissue[nearMid] === Tissue.None || tissue[farMid] === Tissue.None || tissue[farEnd] === Tissue.None) return central;
  if (tissue[nearMid] === Tissue.Lung) return 0;
  if (tissue[farMid] === Tissue.Lung || tr[farMid]! <= TRANSMISSION_FLOOR * 1.01) return central;
  if (tissue[farEnd] === Tissue.Lung) return 0;
  return tr[nearMid]! * Math.min(1, tr[farEnd]! / tr[farMid]!);
}

/**
 * The march of the beam (decisions 144 and 299). Each line marches its own pencil, and the transmission a line's echo pays
 * at a depth is the mean of open pencils times the PSF-weighted open fraction.
 * Lung lines in the aperture window contribute zero transmission (air reflects ~99.9%), casting a physical penumbra on
 * adjacent cardiac tissue, while `lungShare` records the lung-covered aperture fraction (0..1) so pleural echoes and
 * reverberation taper smoothly across the beam width instead of ending on a one-line step.
 */
export function beamMarch(
  re: Float32Array,
  im: Float32Array,
  tr: Float32Array,
  ti: Uint8Array,
  atten: Float32Array,
  spec: PolarFrameSpec,
  contact: number,
  prefix: Float32Array,
  looks = 1,
  clutter: {
    re: Float32Array;
    im: Float32Array;
    heart: Uint8Array;
    fAtten: number;
    steerKTx?: number;
    steerKRx?: number;
  } | null = null,
  spatialCompound = 0,
  lungShare: Float32Array | null = null,
  atrialShadow: { st: Uint8Array; lineDhz: Float32Array; iasGain?: Float32Array } | null = null,
  lungPlGainOut: Float32Array | null = null,
  lungRevGainOut: Float32Array | null = null,
  mineral?: {
    /** Input local volume fractions, reused as the pencil and then aperture transmission. */
    fraction: Float32Array;
    /** With a separate fundamental path, holds its local mineral fractions on input. */
    doppler: Float32Array;
    /** Local two-way loss at f0 in Np. Reused for the pencil pressure, then the aperture mean. */
    fundamental?: Float32Array;
    frequencyMHz: number;
    fAtten: number;
  },
  harmonic?: { frequencyMHz: number; direct?: Float32Array },
  pleura?: { range: Float32Array; path: Float32Array; wall: Float32Array },
): void {
  const { lines, samples } = spec;
  const n = lines * samples;
  const dr = spec.depthCm / samples;
  const dTheta = spec.sectorRad / lines;
  const fundamental = mineral?.fundamental;
  const spread = fundamental ? TX_APERTURE_SPREAD : Math.max(0, Math.min(1, spatialCompound));
  const refCap = REFRACT_MAX_TOTAL_NP * (1 - REFRACT_COMP_SUPPRESS * spread);
  // 1. each line's pencil: the transmission reaching each body-tissue sample, without the probe's coupling, kept in `tr`
  for (let li = 0; li < lines; li++) {
    let t = 1, tx = 1, txMineralCm = 0;
    let bodyCount = 0;
    let thicknessCm = 0;
    let refAcc = 0;
    const liL = li > 0 ? li - 1 : 0;
    const liR = li < lines - 1 ? li + 1 : lines - 1;
    for (let si = 0; si < samples; si++) {
      const i = li * samples + si;
      const tis = ti[i]!;
      if (tis === Tissue.Lung) {
        // Pass L's exclusive pencil integral, including the crossed mineral.
        // Neither receive apodization nor contact is a propagation loss per bounce.
        if (pleura) pleura.path[li] = t * Math.exp(-mineralAttenNp(thicknessCm, mineral?.fAtten ?? 0));
        break;
      }
      if (tis === Tissue.None) continue;
      tr[i] = t;
      // Same exclusive pencil prefix as GLSL pass L. Keep the access map
      // independent of how much harmonic energy the receive band selects.
      if (harmonic) {
        const gain = harmonicEchoGain(t, bodyCount * dr, spec.focusCm, harmonic.frequencyMHz);
        const direct = harmonic.direct?.[i] ?? 0;
        for (let k = 0; k < looks; k++) {
          const j = k * n + i;
          re[j] = re[j]! * gain + direct;
          im[j] = im[j]! * gain;
          if (clutter) {
            clutter.re[j] = clutter.re[j]! * Math.min(1, gain);
            clutter.im[j] = clutter.im[j]! * Math.min(1, gain);
          }
        }
        bodyCount++;
      }
      // The front face can reflect before the pulse pays for crossing this cell.
      if (mineral) {
        const fraction = mineral.fraction[i]!;
        mineral.fraction[i] = thicknessCm > 0 ? Math.exp(-mineralAttenNp(thicknessCm, mineral.fAtten)) : 1;
        const txFill = fundamental ? mineral.doppler[i]! : fraction;
        mineral.doppler[i] = txMineralCm > 0 ? Math.exp(-mineralAttenNp(txMineralCm, mineral.frequencyMHz)) : 1;
        txMineralCm += txFill * dr;
        thicknessCm += fraction * dr;
      }
      const refNp = refractionEdgeLossNp(
        tis,
        ti[liL * samples + si]!,
        ti[liR * samples + si]!,
        dr,
        spread,
      );
      let refStep = 0;
      if (refNp > 0) {
        refStep = Math.min(refNp, Math.max(0, refCap - refAcc));
        refAcc += refStep;
      } else if (refAcc > 0) {
        refAcc = Math.max(0, refAcc - REFRACT_DECAY_NP_PER_CM * dr);
      }
      if (fundamental) {
        const loss = fundamental[i]!;
        fundamental[i] = tx;
        tx = Math.max(TRANSMISSION_FLOOR, tx * Math.exp(-(loss + refStep)));
      }
      t *= Math.exp(-(atten[i]! + refStep));
      if (t < TRANSMISSION_FLOOR) t = TRANSMISSION_FLOOR;
    }
  }
  // 2. the window mean of the pencils at each depth over all in-body lines (lung lines contribute 0 transmission)
  const countBody = new Int32Array(lines + 1);
  const countLung = new Int32Array(lines + 1);
  if (lungShare) lungShare.fill(0);
  const sideSum = new Float32Array(lines);
  const txPrefix = new Float64Array(lines + 1);
  const mineralB = new Float32Array(lines);
  const mineralD = new Float32Array(lines);
  const steerSlope = Math.tan(COMPOUND_STEER_RAD * spatialCompound);
  // Work from deep to shallow so every shorter prefix still holds its pencil transmission.
  for (let si = samples - 1; si >= 0; si--) {
    const r = (si + 0.5) * dr;
    // Opposite subapertures converge on the same scatterer. At 1/4 and 3/4 of its
    // depth the lateral offsets subtend slopes 3a/r and a/(3r), for aperture offset a.
    const slope = Math.min(steerSlope, FOCUS_HALF_APERTURE_MM / (10 * r));
    const nearLines = Math.round(Math.atan(3 * slope) / dTheta);
    const farLines = Math.round(Math.atan(slope / 3) / dTheta);
    const K = beamWindowHalfLines(r, spec.focusCm, dTheta, spread);
    const weights = pleuralWeights[K]!;
    let acc = 0, txAcc = 0;
    let firstMineral = lines, lastMineral = -1;
    let bodyCnt = 0;
    let lungCnt = 0;
    prefix[si] = 0;
    countBody[0] = 0;
    countLung[0] = 0;
    for (let li = 0; li < lines; li++) {
      const i = li * samples + si;
      const t = ti[i]!;
      if (t !== Tissue.None) {
        bodyCnt++;
        if (t === Tissue.Lung) lungCnt++;
        else {
          acc += tr[i]!;
          if (fundamental) txAcc += fundamental[i]!;
          if (mineral && (mineral.fraction[i]! < 1 || mineral.doppler[i]! < 1)) {
            firstMineral = Math.min(firstMineral, li);
            lastMineral = li;
          }
        }
      }
      if (nearLines > 0 && si > 1 && clutter?.heart[i] === 2) {
        sideSum[li] = obliqueTransmission(tr, ti, samples, lines, si, li - nearLines, li - farLines, tr[i]!) +
          obliqueTransmission(tr, ti, samples, lines, si, li + nearLines, li + farLines, tr[i]!);
      }
      prefix[(li + 1) * samples + si] = acc;
      txPrefix[li + 1] = txAcc;
      countBody[li + 1] = bodyCnt;
      countLung[li + 1] = lungCnt;
    }
    // Average transmitted pressures, not dB. Weight the aperture by its surviving
    // non-mineral pressure so a blocked neighbour cannot illuminate a plaque.
    // Keep the unmodified pencil row until both frequencies have been integrated.
    const mineralR = mineralApertureRadius(r, spec.focusCm, dTheta, K);
    const radius = Math.min(Math.max(1, K), Math.ceil(mineralR));
    if (mineral && lastMineral >= 0) {
      const lo = Math.max(0, firstMineral - radius);
      const hi = Math.min(lines - 1, lastMineral + radius);
      for (let li = lo; li <= hi; li++) {
        let sum = 0, bMode = 0, txSum = 0, txWeighted = 0;
        for (let q = Math.max(0, li - radius); q <= Math.min(lines - 1, li + radius); q++) {
          const j = q * samples + si;
          if (ti[j] === Tissue.None || ti[j] === Tissue.Lung) continue;
          const rayWeight = mineralRayWeight(q - li, mineralR);
          if (rayWeight <= 0) continue;
          const w = tr[j]! * rayWeight;
          const txWeight = fundamental ? fundamental[j]! * rayWeight : w;
          sum += w;
          bMode += w * mineral.fraction[j]!;
          txSum += txWeight;
          txWeighted += txWeight * mineral.doppler[j]!;
        }
        mineralB[li] = sum > 0 ? bMode / sum : 1;
        mineralD[li] = txSum > 0 ? txWeighted / txSum : 1;
      }
      for (let li = lo; li <= hi; li++) {
        mineral.fraction[li * samples + si] = mineralB[li]!;
        mineral.doppler[li * samples + si] = mineralD[li]!;
      }
    }
    for (let li = 0; li < lines; li++) {
      const i = li * samples + si;
      const t = ti[i]!;
      if (t === Tissue.None) continue;
      const a = Math.max(0, li - K),
        b = Math.min(lines, li + K + 1);
      const nBody = countBody[b]! - countBody[a]!;
      const nLung = countLung[b]! - countLung[a]!;
      // At a sample centre, the first hit and all deeper bins have r >= r_q.
      // Only mixed apertures need a quadrature. Preserve open-path calibration.
      let share = nLung > 0 ? 1 : 0;
      if (nLung > 0 && nLung < nBody) {
        let total = 0, covered = 0;
        for (let q = a; q < b; q++) {
          const kind = ti[q * samples + si]!;
          if (kind === Tissue.None) continue;
          const w = Math.fround(weights[Math.abs(q - li)]!);
          total += w;
          if (kind === Tissue.Lung) covered += w;
        }
        share = covered / total;
      }
      if (lungShare) lungShare[i] = share;
      if (t !== Tissue.Lung && nBody > nLung) {
        if (fundamental) fundamental[i] = (txPrefix[b]! - txPrefix[a]!) / (nBody - nLung) * (1 - share);
        const axial = (prefix[b * samples + si]! - prefix[a * samples + si]!) / (nBody - nLung) * (1 - share);
        tr[i] = nearLines > 0 && si > 1 && clutter?.heart[i] === 2
          ? 0.5 * axial + 0.25 * (1 - share) * sideSum[li]!
          : axial;
      }
    }
  }
  // 3. the probe's coupling, the same on every line (the whole aperture fires each one), and the echoes scaled
  const drop = contactCoupling(contact);
  if (lungPlGainOut) lungPlGainOut.fill(1);
  if (lungRevGainOut) lungRevGainOut.fill(1);
  for (let li = 0; li < lines; li++) {
    const base = li * samples;
    let transmission = drop, txTransmission = drop;
    let lungScale = -1;
    let lungEntryR = -1;
    let lungPlGain = 1;
    let lungRevGain = 1;
    let soft = drop;
    let wall = -1;
    let seenFluid = false;
    const steer = !pleura && clutter?.steerKTx !== undefined && clutter.steerKRx !== undefined
      ? steeringGain(Math.fround(Math.sin(-spec.sectorRad / 2 + dTheta * (li + 0.5))), clutter.steerKTx, clutter.steerKRx)
      : 1;
    const softStep = clutter
      ? Math.exp(-ATTEN_NP_PER_DB * SOFT_TISSUE_ATTEN_DB * clutter.fAtten * dr)
      : 1;
    for (let si = 0; si < samples; si++) {
      const i = base + si;
      const t = ti[i]!;
      if (t === Tissue.None) {
        tr[i] = transmission;
        if (mineral) mineral.doppler[i] = txTransmission;
        continue;
      }
      if (t === Tissue.Lung) {
        const r = (si + 0.5) * dr;
        const isEntry = lungScale < 0;
        if (isEntry) {
          lungScale = transmission;
          lungEntryR = pleura ? pleura.range[li]! : r;
          if (pleura) pleura.wall[li] = wall;
          tr[i] = transmission;
          if (clutter && wall > 0 && !seenFluid) {
            const softRef = Math.max(TRANSMISSION_FLOOR, soft * wall);
            const dhz = atrialShadow ? atrialShadow.lineDhz[li]! : 0;
            lungPlGain = pleuralBloodEnhanceGain(lungScale, softRef, dhz, lungEntryR, spec.focusCm);
            lungPlGain *= retroAtrialGain(lungScale, softRef, dhz, lungEntryR, 0.85);
            lungRevGain = Math.sqrt(periBloodEnhanceGain(lungScale, softRef, dhz));
          } else if (clutter && seenFluid) {
            const softRef = Math.max(TRANSMISSION_FLOOR, wall > 0 ? soft * wall : soft);
            lungPlGain = effusionEnhanceCap(lungScale, softRef);
            lungRevGain = Math.sqrt(lungPlGain);
          } else {
            lungPlGain = 1;
            lungRevGain = 1;
          }
          if (lungPlGainOut) lungPlGainOut[li] = lungPlGain;
          if (lungRevGainOut) lungRevGainOut[li] = lungRevGain;
        } else tr[i] = 0;
        if (mineral) mineral.doppler[i] = isEntry ? txTransmission : 0;
        // The complex lung signal is assembled after all ray gains are known.
        // Keep the standalone beamMarch contract for callers supplying their own echoes.
        if (!pleura) {
          const scale = lungScale * (lungShare ? lungShare[i]! : 1) * (isEntry ? lungPlGain : lungRevGain);
          const softR = clutter ? Math.exp(-ATTEN_NP_PER_DB * SOFT_TISSUE_ATTEN_DB * clutter.fAtten * r) : 0;
          const loss = (wall < 0 ? Math.min(softR, lungScale) : drop * softR * wall) *
            lungClutterDecay(r, lungEntryR, steer);
          for (let k = 0; k < looks; k++) {
            const j = k * n + i;
            re[j] = re[j]! * scale + (clutter ? clutter.re[j]! * loss : 0);
            im[j] = im[j]! * scale + (clutter ? clutter.im[j]! * loss : 0);
          }
        }
        continue;
      }
      transmission = Math.max(TRANSMISSION_FLOOR, drop * tr[i]!);
      tr[i] = transmission;
      let loss = 0;
      const softAt = soft;
      if (clutter) {
        if (clutter.heart[i] && wall < 0) wall = Math.min(1, transmission / soft);
        loss = clutterLoss(transmission, soft, wall);
        soft *= softStep;
        if (soft < TRANSMISSION_FLOOR) soft = TRANSMISSION_FLOOR;
      }
      const stId = atrialShadow ? atrialShadow.st[i]! : 0;
      let echoGain = 1;
      if (atrialShadow && clutter) {
        if (
          stId === Structure.LaWall ||
          stId === Structure.RaWall ||
          stId === Structure.InteratrialSeptum
        ) {
          echoGain = atrialMyoShadowGain(
            transmission,
            softAt,
            atrialShadow.lineDhz[li]!,
            lungShare ? lungShare[i]! : 0,
            stId === Structure.InteratrialSeptum ? atrialShadow.iasGain?.[i] ?? 1 : 1,
          );
          if (stId === Structure.InteratrialSeptum && softAt > transmission && transmission > 0.0003) {
            const lsIas = lungShare ? lungShare[i]! : 0;
            const dhzIas = Math.abs(atrialShadow.lineDhz[li]!);
            if (dhzIas > 0.7 && lsIas < 0.25 && transmission < 0.0022) {
              const uDeep = Math.min(1, Math.max(0, (0.0022 - transmission) / 0.0014));
              const uFloor = Math.min(1, (transmission - 0.0003) / 0.0004);
              const uAp = Math.min(1, (dhzIas - 0.7) / 0.2);
              const mGain = atrialShadow.iasGain?.[i] ?? 1;
              echoGain *= 1 + 1.35 * (uDeep * uDeep * (3 - 2 * uDeep)) * (uFloor * uFloor * (3 - 2 * uFloor)) * (uAp * uAp * (3 - 2 * uAp)) * (1 - Math.max(0, lsIas) / 0.25) * mGain;
            }
          }
          if (stId === Structure.LaWall && wall > 0 && !seenFluid) {
            const softRef = Math.max(TRANSMISSION_FLOOR, softAt * wall);
            echoGain *= lvBloodEnhanceGain(transmission, softRef, atrialShadow.lineDhz[li]!);
            echoGain *= retroAtrialGain(transmission, softRef, atrialShadow.lineDhz[li]!, (si + 0.5) * dr, 0.55);
          }
        } else if (
          t === Tissue.VesselWall &&
          (stId === Structure.AorticRoot || stId === Structure.AscendingAorta)
        ) {
          const dhzAbs = Math.abs(atrialShadow.lineDhz[li]!);
          const ls = lungShare ? lungShare[i]! : 0;
          if (dhzAbs > 0.6 && softAt > transmission && transmission > 0.00005 && ls < 0.25) {
            const uAp = Math.min(1, (dhzAbs - 0.6) / 0.25);
            const apicalAo = uAp * uAp * (3 - 2 * uAp);
            const uTr = Math.min(1, (transmission - 0.00005) / 0.00013);
            const trGate = uTr * uTr * (3 - 2 * uTr);
            const lungGate = 1 - Math.max(0, ls) / 0.25;
            const rawAo = Math.min(12, Math.pow((2.2 * softAt) / Math.max(transmission, 0.00012), 0.9));
            echoGain = 1 + (rawAo - 1) * apicalAo * trGate * lungGate;
          }
        } else if (
          t === Tissue.Myocardium &&
          stId >= Structure.LvWallSeptal &&
          stId <= Structure.LvApex
        ) {
          const softRef = Math.max(TRANSMISSION_FLOOR, wall > 0 ? softAt * wall : softAt);
          const dhz = atrialShadow.lineDhz[li]!;
          echoGain = lvBloodEnhanceGain(transmission, softRef, dhz) * lvLongitudinalGain(transmission, softRef, dhz);
        } else if (
          wall > 0 &&
          !seenFluid &&
          (t === Tissue.Pericardium ||
            stId === Structure.PericardialFat ||
            stId === Structure.PosteriorMediastinum ||
            stId === Structure.Diaphragm ||
            stId === Structure.DescendingAorta)
        ) {
          const softRef = Math.max(TRANSMISSION_FLOOR, softAt * wall);
          echoGain = periBloodEnhanceGain(transmission, softRef, atrialShadow.lineDhz[li]!);
          if (t === Tissue.Pericardium || stId === Structure.PericardialFat)
            echoGain *= retroAtrialGain(transmission, softRef, atrialShadow.lineDhz[li]!, (si + 0.5) * dr, 0.55);
        }
      }
      if (seenFluid && clutter && t !== Tissue.Fluid && t !== Tissue.Blood) {
        const softRef = Math.max(TRANSMISSION_FLOOR, wall > 0 ? softAt * wall : softAt);
        echoGain = Math.min(echoGain, Math.max(echoGain, 1) * effusionEnhanceCap(transmission, softRef));
      }
      if (t === Tissue.Fluid) seenFluid = true;
      // Recovery and posterior enhancement are calibrated against tissue alone.
      // Mineral comes last, including below the soft-path floor. Never undo its loss.
      if (mineral) {
        const txSoft = fundamental ? Math.max(TRANSMISSION_FLOOR, drop * fundamental[i]!) : transmission;
        txTransmission = txSoft * mineral.doppler[i]!;
        mineral.doppler[i] = txTransmission;
        transmission *= mineral.fraction[i]!;
        tr[i] = transmission;
      }
      const trEcho = transmission * echoGain;
      for (let k = 0; k < looks; k++) {
        re[k * n + i] =
          re[k * n + i]! * trEcho + (clutter ? clutter.re[k * n + i]! * loss : 0);
        im[k * n + i] =
          im[k * n + i]! * trEcho + (clutter ? clutter.im[k * n + i]! * loss : 0);
      }
    }
  }
}

/** A grain field above its threshold, 0–1. */
const grainAbove = (g: number): number =>
  g > GRAIN_THRESHOLD ? (g - GRAIN_THRESHOLD) / (1 - GRAIN_THRESHOLD) : 0;

/**
 * Coefficient (0–1) of the parenchymal grains at a lattice coordinate (decision 145).
 */
export function grainCoef(
  x: number,
  y: number,
  z: number,
  latA: Uint8Array,
  latB: Uint8Array,
  latC: Uint8Array,
): number {
  return (
    0.25 * grainAbove(latticeNoise3(x, y, z, latA)) +
    0.5 * grainAbove(latticeNoise3(x, y, z, latB)) +
    0.25 * grainAbove(latticeNoise3(x, y, z, latC))
  );
}

export function torsoToHeartDir(
  f: {
    ex: { x: number; y: number; z: number };
    ey: { x: number; y: number; z: number };
    ez: { x: number; y: number; z: number };
  },
  d: { x: number; y: number; z: number },
) {
  return {
    x: d.x * f.ex.x + d.y * f.ex.y + d.z * f.ex.z,
    y: d.x * f.ey.x + d.y * f.ey.y + d.z * f.ey.z,
    z: d.x * f.ez.x + d.y * f.ez.y + d.z * f.ez.z,
  };
}
