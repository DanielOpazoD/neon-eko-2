import { mmodeClutterClock } from './mmodeScatter';
import { LATERAL_TAPS, MAX_LATERAL_RADIUS } from '../acoustic/psf';
import { Tissue } from '@/simulator/anatomy/tissue';
import { latticeNoise3 } from '@/core/noise';
import { smoothstep } from '@/core/vec3';
import {
  ATTEN_NP_PER_DB,
  TX_APERTURE_SPREAD,
  chestWallPathSurvival,
  chestWallScreen,
  LOOK_SHIFT,
  PHASOR_NORM,
  PLEURA_AMP,
  PLEURA_BASE,
  PLEURA_DEPTH_FREQ,
  pleuralPressure,
  PLEURA_LINE_FREQ,
  PLEURA_Z,
  pleuraFarAberration,
  pleuralDiffuseModulation,
  pleuralApertureEcho,
  pleuralCoda,
  pleuralHaze,
  pleuralRecessPressure,
  pleuralSupport,
  contactCoupling,
  lungClutterDecay,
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
} from '../acoustic/acoustics';
import { beamWindowHalfLines, chestWallClutter, chestWallReverbAt, pleuralWeights, type LineContext } from './beamMarch';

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
    pleuralPressure(coherence) *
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

/** The specular part of the pulse is phase locked across looks. */
function addReturn(
  ctx: LineContext, li: number, idx: number, r: number, specular: number, diffuse: number,
  looks: number, re: Float32Array, im: Float32Array, mPulse = 0,
): void {
  const { latA, latB, latC } = ctx;
  const incAxial = ctx.line ? ctx.line.kernels.incoherentAxial : 1;
  const nFrame = ctx.spec.lines * ctx.spec.samples;
  const R = SCATTER_FREQ_RATIO;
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
    const j = k * nFrame + idx;
    re[j]! += specular + diffuse * zr;
    im[j]! += diffuse * zi;
  }
}

interface PleuralRays {
  entry: Int32Array;
  range: Float32Array;
  echo: Float32Array;
  coherence: Float32Array;
  path: Float32Array;
  wall: Float32Array;
  primaryGain: Float32Array;
  reverbGain: Float32Array;
}

/** A single M-mode pulse needs only per-pencil data, not a full polar frame. */
export class MmodePleuralRays implements PleuralRays {
  entry: Int32Array;
  range: Float32Array;
  echo: Float32Array;
  coherence: Float32Array;
  path: Float32Array;
  wall: Float32Array;
  primaryGain: Float32Array;
  reverbGain: Float32Array;
  transmission: Float32Array;

  constructor(lines: number) {
    this.entry = new Int32Array(lines);
    this.range = new Float32Array(lines);
    this.echo = new Float32Array(lines);
    this.coherence = new Float32Array(lines);
    this.path = new Float32Array(lines);
    this.wall = new Float32Array(lines);
    this.primaryGain = new Float32Array(lines);
    this.reverbGain = new Float32Array(lines);
    this.transmission = new Float32Array(lines);
  }
}

/**
 * Integrate the delays, not the entry depths. Averaging depths at a stepped
 * curtain would place an A-line at a range where no reflecting surface exists.
 * The primary has a fractional axial delay and may spill one centre forward.
 */
export function drawLungFrame(
  ctx: LineContext, rays: PleuralRays, share: Float32Array | null, ti: Uint8Array, tr: Float32Array,
  looks: number, re: Float32Array, im: Float32Array,
  pulse?: { li: number; steer: number; transmission: Float32Array },
  peakScale = ctx.line?.kernels.reference.coherentPeakScale ?? 1,
  structures?: Uint8Array,
): void {
  const { dr, spec } = ctx;
  const { lines, samples } = spec;
  const dTheta = spec.sectorRad / lines;
  const drop = contactCoupling(ctx.contact);
  // A sweep along the long axis samples a broad pleural recess, as
  // does the cervical aperture above the arch. Elsewhere the tail
  // shortens as the individual ray turns transverse to the heart.
  const broad = Math.max(smoothstep(0.7, 0.95, Math.abs(ctx.latH.z)), smoothstep(5.3, 6.5, ctx.beam.origin.y));
  const kernels = ctx.line?.kernels;
  // The compounded receive band retains half the single-pulse early coda power.
  const earlyScale = pulse ? 1 : Math.SQRT1_2;
  const mPulse = ctx.line ? mmodeClutterClock(ctx.scene.physics, ctx.line.bloodCells) : 0;
  const end = pulse ? pulse.li + 1 : lines;
  for (let li = pulse?.li ?? 0; li < end; li++) {
    const base = pulse ? 0 : li * samples;
    const theta = -spec.sectorRad / 2 + (spec.sectorRad * (li + 0.5)) / lines;
    const sinT = Math.fround(Math.sin(theta));
    const cosT = Math.fround(Math.cos(theta));
    const longAxisCos = ctx.fwdH.z * cosT + ctx.latH.z * sinT;
    const axis = Math.abs(longAxisCos);
    const recessLength = Math.max(0.85 * smoothstep(0.5, 0.7, axis), broad * (0.5 + 0.5 * smoothstep(0.1, 0.4, axis)));
    const dz = ctx.beam.forward.z * cosT + ctx.beam.lateral.z * sinT;
    const grazing = 1 - smoothstep(0.14, 0.36, Math.abs(dz));
    const edge = Math.min(li, lines - 1 - li);
    const steer = pulse?.steer ?? steeringGain(sinT, ctx.steerKTx, ctx.steerKRx);
    const [, screenIm] = chestWallScreen(ctx.beam, theta, ctx.scene.thorax.chestWall, ctx.scene.physics);
    const start = pulse ? Math.max(0, rays.entry[li]! - 1) : 0;
    for (let si = start; si < samples; si++) {
      const idx = base + si;
      if (ti[idx] === Tissue.None) continue;
      const r = (si + 0.5) * dr;
      // The full receive aperture can intersect an adjacent recess even
      // while the central ray is still in soft tissue. Keep the actual
      // propagation and tissue labels, add only an incoherent return.
      if (structures && r > 4) {
        const coverage = pleuralSupport(structures[idx]!, grazing);
        if (coverage > 0) {
          // At grazing angles the adjacent and direct paths overlap.
          const side = (1 - 0.3 * grazing) * coverage * smoothstep(4, 7, r) * Math.sqrt(steer) * drop *
            pleuralRecessPressure(r, tr[idx]! / drop, reverbModulation(ctx, li, r), ctx.fAtten, coverage, ctx.scene.thorax.apicalNotchCm);
          addReturn(ctx, li, idx, r, 0, side, looks, re, im);
        }
      }
      if (share && share[idx] === 0 && (si + 1 === samples || share[idx + 1] === 0)) continue;
      const K = beamWindowHalfLines(r, spec.focusCm, dTheta, TX_APERTURE_SPREAD);
      const weights = pleuralWeights[K]!;
      const modulation = reverbModulation(ctx, li, r, mPulse);
      const late = reverbModulation(ctx, li, r - Math.max(0, rays.range[li]!), mPulse);
      const rough = Math.sqrt(late);
      let weight = 0, specular = 0, diffuse = 0;
      for (let q = Math.max(0, li - K); q <= Math.min(lines - 1, li + K); q++) {
        if (!pulse && ti[q * samples + si] === Tissue.None) continue;
        const w = weights[Math.abs(q - li)]!;
        weight += w;
        const k = rays.entry[q]!;
        if (k < 0 || k > si + 1) continue;
        const rp = rays.range[q]!, echo = rays.echo[q]!, coh = rays.coherence[q]!;
        const t = pulse ? pulse.transmission[q]! : tr[q * samples + k]!;
        if (si <= k) {
          const fraction = k === 0 ? 1 : Math.max(0, 1 - Math.abs(r - rp) / dr);
          const scale = kernels ? kernels.single * kernels.lateralCoherent[si]! : 1;
          specular += peakScale * scale * w * fraction * echo * pleuraAmplitude(ctx, li, rp, t, coh, steer) * rays.primaryGain[q]!;
        } else {
          const gain = w * steer * t * rays.reverbGain[q]!;
          // A single pulse retains diffuse clutter rejected by compounding.
          // Apply the same half-power ratio to the harmonic rejection in
          // pressure, leaving the primary and coherent multiples unchanged.
          const filtered = pleuralDiffuseModulation(r, rp, modulation, ctx.harm ? 1 : 0);
          const early = pulse ? modulation + Math.SQRT1_2 * (filtered - modulation) : earlyScale * filtered;
          const scale = kernels ? kernels.smooth * kernels.lateralCoherent[si]! : 1;
          // Partition pulse power between phase-locked and rough returns.
          const multiple = gain * pleuralApertureEcho(r, rp, rays.path[q]!, coh * echo, sinT, screenIm);
          specular += scale * 0.8 * multiple;
          diffuse += 0.6 * multiple;
          // Rough facets contribute linearly in streamer power. Bound the
          // combined amplitude before the coda squares it at oblique incidence.
          const scatter = 4.2 * (1 - coh) * Math.abs(sinT);
          const feedback = 0.5 + 0.25 * coh * Math.max(0, rays.wall[q]!);
          const delayed = Math.min(3, (late * feedback + rough * scatter) / (1 + 0.8 * Math.abs(screenIm)));
          // Probe contact scales the return once, independently of the tissue path.
          diffuse += gain * (pleuralCoda(r, rp, early, delayed, ctx.fAtten) + pleuralHaze(r, rp, t / drop, coh, late, longAxisCos));
        }
      }
      specular /= weight;
      diffuse /= weight;
      if (kernels && edge < MAX_LATERAL_RADIUS) {
        // formEnvelope clamps lateral taps to the sector. Identical phasors
        // add in pressure, so replace Σ w² by (Σ w)² for the repeated taps.
        const ref = kernels.reference;
        const row = Math.min(ref.lateralRadius.length - 1, Math.floor(r / kernels.frameDr));
        const radius = ref.lateralRadius[row]!;
        const endTap = Math.min(MAX_LATERAL_RADIUS, Math.trunc((radius + 1) / cosT));
        if (edge < endTap) {
          const mid = row * LATERAL_TAPS + MAX_LATERAL_RADIUS;
          let power = 0, repeated = 0, repeatedPower = 0;
          for (let j = 0; j <= endTap; j++) {
            const x = j * cosT, i = Math.floor(x);
            const a = i <= radius ? ref.lateral[mid + i]! : 0;
            const b = i < radius ? ref.lateral[mid + i + 1]! : 0;
            const w = a + (b - a) * (x - i);
            power += (j === 0 ? 1 : 2) * w * w;
            if (j >= edge) {
              repeated += w;
              repeatedPower += w * w;
            }
          }
          diffuse *= Math.sqrt(1 + (repeated * repeated - repeatedPower) / power);
        }
      }
      const k = rays.entry[li]!;
      if (k >= 0 && si > k) {
        // Deep pleural recesses carry a tail beyond the first few multiples.
        // Leave the near-field A-lines at their measured pulse delays.
        const rp = rays.range[li]!;
        // Transverse rays cross the recess over a shorter path. The
        // returning field also contains stationary chest-wall scatter,
        // except at grazing incidence where it follows the moving pleura.
        const aperture = (steer + 0.4 * grazing * (1 - steer)) * recessLength;
        const tail = late + 0.3 * (1 - grazing) * (modulation - late);
        diffuse += smoothstep(3, 4, rp) * smoothstep(0.05, 0.9, r - rp) * aperture * drop *
          pleuralRecessPressure(r, tr[base + k]! / drop, tail, ctx.fAtten, 0.33 * grazing, ctx.scene.thorax.apicalNotchCm);
      }
      if (k >= 0 && si > k && ctx.clutter > 0) {
        const soft = Math.exp(-ATTEN_NP_PER_DB * SOFT_TISSUE_ATTEN_DB * ctx.fAtten * r);
        const wall = rays.wall[li]!;
        const loss = (wall < 0 ? Math.min(soft, tr[base + k]!) : drop * soft * wall) *
          lungClutterDecay(r, rays.range[li]!, steer);
        diffuse += chestWallClutter(ctx, li, r) * chestWallPathSurvival(r, ctx.harm ? 1 : 0) * loss;
        if (!pulse) specular += chestWallReverbAt(ctx, li, si, r) * loss;
      }
      addReturn(ctx, li, idx, r, specular, diffuse, looks, re, im, mPulse);
    }
  }
}
