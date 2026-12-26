import type { PolarFrameSpec } from '../types';
import { Tissue } from '@/simulator/anatomy/tissue';
import { latticeNoise3 } from '@/core/noise';
import {
  ATTEN_NP_PER_DB,
  BLOOD_DECORRELATION_CELLS,
  chestWallPathSurvival,
  LOOK_SHIFT,
  PHASOR_NORM,
  PLEURA_AMP,
  PLEURA_BASE,
  PLEURA_DEPTH_FREQ,
  PLEURA_DIFFUSE_FLOOR,
  PLEURA_LINE_FREQ,
  PLEURA_SLOPE_WINDOW_CM,
  PLEURA_Z,
  pleuraFarAberration,
  pleuralCoherence,
  pleuralDiffuseModulation,
  pleuralIncidenceCos,
  pleuralReverberation,
  REVERB_MOD_DEPTH_FREQ,
  REVERB_MOD_LINE_FREQ,
  REVERB_MOD_Z,
  REVERB_STREAM_ANGLE_FREQ,
  REVERB_STREAM_DEPTH_FREQ,
  REVERB_STREAM_Z,
  reverbEnvMod,
  REVERB_PHASOR_IM_A,
  REVERB_PHASOR_IM_B,
  REVERB_PHASOR_LINE_FREQ,
  REVERB_PHASOR_RE_A_Z,
  REVERB_PHASOR_RE_B,
  SCATTER_FREQ,
  SCATTER_FREQ_RATIO,
  SOFT_TISSUE_ATTEN_DB,
  steeringGain,
  TRANSMISSION_FLOOR,
} from '../acoustic/acoustics';
import { beamWindowHalfLines, chestWallClutter, chestWallReverbAt, type LineContext } from './beamMarch';

const [RRB_X, RRB_Y, RRB_Z] = REVERB_PHASOR_RE_B;
const [RIA_X, RIA_Y, RIA_Z] = REVERB_PHASOR_IM_A;
const [RIB_X, RIB_Y, RIB_Z] = REVERB_PHASOR_IM_B;

function pleuraAmplitude(
  ctx: LineContext,
  li: number,
  r: number,
  entryT: number,
  coherence: number,
  steerG: number,
): number {
  return (
    steerG *
    entryT *
    (PLEURA_BASE +
      PLEURA_AMP *
        latticeNoise3(li * PLEURA_LINE_FREQ, r * PLEURA_DEPTH_FREQ, PLEURA_Z, ctx.latA)) *
    (PLEURA_DIFFUSE_FLOOR + (1 - PLEURA_DIFFUSE_FLOOR) * coherence) *
    pleuraFarAberration(r)
  );
}

function reverbModulation(ctx: LineContext, li: number, r: number, mPulse = 0): number {
  const { sectorRad, lines } = ctx.spec;
  const theta = -0.5 * sectorRad + (sectorRad * (li + 0.5)) / Math.max(1, lines);
  const fine = latticeNoise3(
    li * REVERB_MOD_LINE_FREQ + mPulse * 0.08,
    r * REVERB_MOD_DEPTH_FREQ,
    REVERB_MOD_Z + mPulse * 0.05,
    ctx.latC,
  );
  const streamer = latticeNoise3(
    theta * REVERB_STREAM_ANGLE_FREQ + mPulse * 0.04,
    r * REVERB_STREAM_DEPTH_FREQ,
    REVERB_STREAM_Z + mPulse * 0.03,
    ctx.latB,
  );
  return reverbEnvMod(fine, streamer);
}

/** The pleural line at sample `idx`: coherent, the same in every look; its specular share follows the incidence. */
export function pleuraEcho(
  ctx: LineContext,
  li: number,
  idx: number,
  r: number,
  entryT: number,
  coherence: number,
  looks: number,
  re: Float32Array,
  im: Float32Array,
  steerG = 1,
  lateralGain = 1,
): void {
  const lk = ctx.line ? ctx.line.kernels : null;
  const nFrame = ctx.spec.lines * ctx.spec.samples;
  let pleura = pleuraAmplitude(ctx, li, r, entryT, coherence, steerG);
  if (lk) pleura *= lk.single * lateralGain;
  for (let k = 0; k < looks; k++) {
    re[k * nFrame + idx] = pleura;
    im[k * nFrame + idx] = 0;
  }
}

/** Reverberation behind the pleura at sample `idx`: incoherent, a phasor tied to the line and the depth per look. */
export function lungEcho(
  ctx: LineContext,
  li: number,
  idx: number,
  r: number,
  entryR: number,
  entryT: number,
  coherence: number,
  looks: number,
  re: Float32Array,
  im: Float32Array,
  clutterEntryT: number,
  clutterScale: number,
  clut: { re: Float32Array; im: Float32Array } | null = null,
  steerG = 1,
  ammFromFrame = false,
): void {
  const { latA, latB, latC } = ctx;
  const incAxial = ctx.line ? ctx.line.kernels.incoherentAxial : 1;
  // M-mode-only smooth per-bin temporal drift on lung reverberation phasors (2D ctx.line === null stays bit-identical).
  const mPulse = ctx.line ? ctx.line.bloodCells / BLOOD_DECORRELATION_CELLS : 0;
  const nFrame = ctx.spec.lines * ctx.spec.samples;
  const R = SCATTER_FREQ_RATIO;
  const nn = pleuralDiffuseModulation(r, entryR, reverbModulation(ctx, li, r, mPulse), ctx.harm && (!ctx.line || ammFromFrame) ? 1 : 0);
  const softT = Math.exp(-ATTEN_NP_PER_DB * SOFT_TISSUE_ATTEN_DB * ctx.fAtten * r);
  let cm = ctx.clutter > 0 ? chestWallClutter(ctx, li, r) : 0;
  let wallReturn = 0;
  if ((clut || ammFromFrame) && ctx.clutter > 0) {
    cm *= chestWallPathSurvival(r, ctx.harm ? 1 : 0);
    // beamMarch already applies steering to the lung path.
    if (clut) wallReturn = chestWallReverbAt(ctx, li, idx - li * ctx.spec.samples, r);
  }
  const pleural = steerG * pleuralReverberation(r, entryR, entryT, nn, coherence, ctx.fAtten);
  const a = clut ? pleural : pleural + cm * Math.min(softT, clutterEntryT) * clutterScale;
  const px2 = li * REVERB_PHASOR_LINE_FREQ + mPulse * 0.24,
    pr = r * SCATTER_FREQ,
    driftZ = mPulse * 0.16;
  for (let k = 0; k < looks; k++) {
    const sx = LOOK_SHIFT[k]![0],
      sy = LOOK_SHIFT[k]![1],
      sz = LOOK_SHIFT[k]![2] + driftZ;
    const zr =
      (latticeNoise3(px2 + sx, pr + sy, REVERB_PHASOR_RE_A_Z + sz, latA) +
        latticeNoise3(px2 + RRB_X + sx, pr * R + RRB_Y + sy, RRB_Z + sz, latB) -
        1) *
      PHASOR_NORM *
      incAxial;
    const zi =
      (latticeNoise3(px2 + RIA_X + sx, pr + RIA_Y + sy, RIA_Z + sz, latC) +
        latticeNoise3(px2 + RIB_X + sx, pr * R + RIB_Y + sy, RIB_Z + sz, latA) -
        1) *
      PHASOR_NORM *
      incAxial;
    re[k * nFrame + idx] = a * zr;
    im[k * nFrame + idx] = a * zi;
    if (clut) {
      clut.re[k * nFrame + idx] = cm * zr + wallReturn;
      clut.im[k * nFrame + idx] = cm * zi;
    }
  }
}

/**
 * The pleura and the reverberations of a frame (decision 221): how square the pleura stands to a line comes from the
 * entries of its neighbours, each taken within PLEURA_SLOPE_WINDOW_CM of its own. Records each lung line's coherence
 * in `lungCoh` so `applyLungMarginPenumbra` can feather partial-aperture lung haze into adjacent heart lines.
 */
export function drawLungFrame(
  ctx: LineContext,
  spec: PolarFrameSpec,
  lungEntry: Int32Array,
  lungEntryEcho: Float32Array,
  looks: number,
  re: Float32Array,
  im: Float32Array,
  tr: Float32Array,
  clutRe: Float32Array,
  clutIm: Float32Array,
  lungCoh: Float32Array,
): void {
  const { dr } = ctx;
  const lines = spec.lines,
    samples = spec.samples;
  const w = Math.floor(PLEURA_SLOPE_WINDOW_CM / dr + 0.5);
  const dTheta = spec.sectorRad / lines;
  const clut = { re: clutRe, im: clutIm };
  lungCoh.fill(0);
  for (let li = 0; li < lines; li++) {
    const e = lungEntry[li]!;
    if (e < 0) continue;
    const near = (j: number): number => {
      const ej = lungEntry[j]!;
      return ej < 0 ? e + w : Math.min(e + w, Math.max(e - w, ej));
    };
    let dEntry = 0,
      span = 1;
    if (li > 0 && li < lines - 1) {
      dEntry = near(li + 1) - near(li - 1);
      span = 2;
    } else if (li > 0) dEntry = e - near(li - 1);
    else if (li < lines - 1) dEntry = near(li + 1) - e;
    const rE = (e + 0.5) * dr;
    const coherence = pleuralCoherence(pleuralIncidenceCos(dEntry * dr, span * rE * dTheta));
    lungCoh[li] = coherence;
    const sinT = Math.fround(Math.sin(-spec.sectorRad / 2 + (spec.sectorRad * (li + 0.5)) / lines));
    const steerG = steeringGain(sinT, ctx.steerKTx, ctx.steerKRx);
    const base = li * samples;
    const entryEcho = lungEntryEcho[li]!;
    pleuraEcho(ctx, li, base + e, rE, 1, coherence, looks, re, im, steerG * entryEcho);
    const tE = Math.max(tr[base + e]!, TRANSMISSION_FLOOR);
    const reverbCoh = coherence * entryEcho;
    for (let si = e + 1; si < samples; si++)
      lungEcho(
        ctx,
        li,
        base + si,
        (si + 0.5) * dr,
        rE,
        1,
        reverbCoh,
        looks,
        re,
        im,
        tE,
        1 / tE,
        clut,
        steerG,
      );
  }
}

/**
 * Partial-aperture pleural haze on non-lung body lines whose beam window straddles a lung margin (`lungShare > 0`):
 * mirrors `GLSL_PASS_B_MAIN` so the lung curtain feathers continuously across the physical beam width instead of
 * jumping from 0 % to 100 % on a single scanline.
 */
export function applyLungMarginPenumbra(
  ctx: LineContext,
  spec: PolarFrameSpec,
  lungEntry: Int32Array,
  lungEntryEcho: Float32Array,
  lungCoh: Float32Array,
  lungShare: Float32Array,
  ti: Uint8Array,
  tr: Float32Array,
  looks: number,
  re: Float32Array,
  im: Float32Array,
  lungPlGain: Float32Array | null = null,
  lungRevGain: Float32Array | null = null,
): void {
  const { dr, latA, latB, latC } = ctx;
  const { lines, samples } = spec;
  const nFrame = lines * samples;
  const dTheta = spec.sectorRad / lines;
  const R = SCATTER_FREQ_RATIO;
  for (let li = 0; li < lines; li++) {
    const base = li * samples;
    let steerG = -1;
    for (let si = 0; si < samples; si++) {
      const idx = base + si;
      const tis = ti[idx]!;
      if (tis === Tissue.None || tis === Tissue.Lung) continue;
      const ls = lungShare[idx]!;
      if (!(ls > 1e-4)) continue;
      const r = (si + 0.5) * dr;
      const K = beamWindowHalfLines(r, spec.focusCm, dTheta, ctx.spatialCompound);
      let qLung = -1;
      for (let step = 1; step <= K; step++) {
        const ql = li - step;
        if (ql >= 0 && ti[ql * samples + si] === Tissue.Lung) {
          qLung = ql;
          break;
        }
        const qr = li + step;
        if (qr < lines && ti[qr * samples + si] === Tissue.Lung) {
          qLung = qr;
          break;
        }
      }
      if (qLung < 0) continue;
      const qEntryK = lungEntry[qLung]!;
      if (qEntryK < 0 || qEntryK > si) continue;
      if (steerG < 0) {
        const sinT = Math.fround(
          Math.sin(-spec.sectorRad / 2 + (spec.sectorRad * (li + 0.5)) / lines),
        );
        steerG = steeringGain(sinT, ctx.steerKTx, ctx.steerKRx);
      }
      const qEntryR = (qEntryK + 0.5) * dr;
      const qEntryT = tr[qLung * samples + qEntryK]!;
      const qCoh = lungCoh[qLung]!;
      const qEcho = lungEntryEcho[qLung]!;
      if (si === qEntryK) {
        const qPlGain = lungPlGain ? lungPlGain[qLung]! : 1;
        const pl =
          ls * qEcho * pleuraAmplitude(ctx, li, r, qEntryT, qCoh, steerG) * qPlGain;
        for (let k = 0; k < looks; k++) re[k * nFrame + idx]! += pl;
      } else {
        const qRevGain = lungRevGain ? lungRevGain[qLung]! : 1;
        const nn = pleuralDiffuseModulation(r, qEntryR, reverbModulation(ctx, li, r), ctx.harm ? 1 : 0);
        const amp =
          ls * steerG * pleuralReverberation(r, qEntryR, qEntryT, nn, qCoh * qEcho, ctx.fAtten) * qRevGain;
        const px2 = li * REVERB_PHASOR_LINE_FREQ,
          pr = r * SCATTER_FREQ;
        for (let k = 0; k < looks; k++) {
          const sx = LOOK_SHIFT[k]![0],
            sy = LOOK_SHIFT[k]![1],
            sz = LOOK_SHIFT[k]![2];
          const zr =
            (latticeNoise3(px2 + sx, pr + sy, REVERB_PHASOR_RE_A_Z + sz, latA) +
              latticeNoise3(px2 + RRB_X + sx, pr * R + RRB_Y + sy, RRB_Z + sz, latB) -
              1) *
            PHASOR_NORM;
          const zi =
            (latticeNoise3(px2 + RIA_X + sx, pr + RIA_Y + sy, RIA_Z + sz, latC) +
              latticeNoise3(px2 + RIB_X + sx, pr * R + RIB_Y + sy, RIB_Z + sz, latA) -
              1) *
            PHASOR_NORM;
          re[k * nFrame + idx]! += amp * zr;
          im[k * nFrame + idx]! += amp * zi;
        }
      }
    }
  }
}
