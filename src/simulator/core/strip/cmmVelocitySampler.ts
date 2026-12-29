import { Tissue } from '@/simulator/anatomy/tissue';
import {
  COLOR_GAIN_MAX_DB,
  colorBloomSamples,
  colorBloodPower,
  colorDepthSnrFactor,
  colorPowerHeadroom,
  DOPPLER_SHADOW_TRANSMISSION,
  relativeTransmission,
} from '@/simulator/doppler/color/colorDoppler';
import { colorSpectralWidthMps } from '@/simulator/doppler/color/kasaiEstimator';
import {
  prepareClutterContext,
  sampleClutterAxialVelocity,
  sampleFlow,
  type FlowSample,
} from '@/simulator/doppler/flow-primitives/flowField';
import type { BeamFrame } from '@/simulator/probe/pose';
import {
  elementPhaseK,
  steeringGain,
} from '@/simulator/renderer/acoustic/acoustics';
import type { PolarFrameSpec, Scene } from '@/simulator/renderer/types';
import type { StripCtx } from '../stripEngine';

export interface CmmVelocitySample {
  velocity: Float32Array;
  sigmaV: Float32Array;
  relTrans: Float32Array;
  /** Headroom of each sample's echo power over its calibrated power (colorPowerHeadroom), for the console's power. */
  powerHeadroom: Float32Array;
  wallVelocity: Float32Array;
  tissue: Uint8Array;
}

/**
 * Colour M-mode: axial flow velocity (+ toward transducer), spectral width σ_v,
 * relative transmission, and myocardial/valve wall clutter velocity along one M-mode ray.
 * The power headroom is the line's own (its transmission, depths and frequency): the console's power is applied per column
 * (writeCmmColumn), so a traced line serves every power.
 */
export function sampleCmmLineVelocity(
  beam: BeamFrame,
  spec: PolarFrameSpec,
  phase: number,
  theta: number,
  scene: Scene,
  mmodeSamples: number,
  lineSt: Uint8Array,
  lineTr: Float32Array,
  lineTi: Uint8Array,
  ctx: StripCtx,
  flowSample: FlowSample,
): CmmVelocitySample {
  const hf = scene.heart.frame;
  const ct = Math.cos(theta),
    sn = Math.sin(theta);
  const dx = beam.forward.x * ct + beam.lateral.x * sn;
  const dy = beam.forward.y * ct + beam.lateral.y * sn;
  const dz = beam.forward.z * ct + beam.lateral.z * sn;
  const dhx = dx * hf.ex.x + dy * hf.ex.y + dz * hf.ex.z;
  const dhy = dx * hf.ey.x + dy * hf.ey.y + dz * hf.ey.z;
  const dhz = dx * hf.ez.x + dy * hf.ez.y + dz * hf.ez.z;
  const ox = beam.origin.x - hf.origin.x;
  const oy = beam.origin.y - hf.origin.y;
  const oz = beam.origin.z - hf.origin.z;
  const ohx = ox * hf.ex.x + oy * hf.ex.y + oz * hf.ex.z;
  const ohy = ox * hf.ey.x + oy * hf.ey.y + oz * hf.ey.z;
  const ohz = ox * hf.ez.x + oy * hf.ez.y + oz * hf.ez.z;
  const F = spec.samples;
  const S = mmodeSamples;
  const velocity = new Float32Array(F).fill(NaN);
  const sigmaV = new Float32Array(F);
  const relTrans = new Float32Array(F);
  const powerHeadroom = new Float32Array(F);
  const wallVelocity = new Float32Array(F);
  const tissue = new Uint8Array(F);
  const dr = spec.depthCm / F;
  const acq = {
    frequencyMHz: ctx.input.settings.frequencyMHz,
    harmonics: ctx.input.settings.harmonics,
  };
  const attenFreqMHz = acq.frequencyMHz;
  const steerK = elementPhaseK(acq.frequencyMHz);
  const steerG = steeringGain(Math.fround(sn), steerK, steerK);
  const steerPow = steerG * steerG;
  for (let si = 0; si < F; si++) {
    const li = Math.min(S - 1, Math.floor(((si + 0.5) / F) * S));
    const r = (si + 0.5) * dr;
    tissue[si] = lineTi[li]!;
    const rel = relativeTransmission(lineTr[li] ?? 0, r, acq);
    const echoPower = tissue[si] === Tissue.Blood ? colorBloodPower(rel, r) : Math.min(1, rel * rel);
    relTrans[si] =
      rel >= DOPPLER_SHADOW_TRANSMISSION
        ? echoPower * colorDepthSnrFactor(r, attenFreqMHz) * steerPow
        : 0;
    powerHeadroom[si] = colorPowerHeadroom(rel, r, attenFreqMHz);
  }
  // Maximum blooming reach along the line (gain up to +20 dB -> 11 samples) so changing gain never re-traces lines
  const maxBloom = colorBloomSamples(COLOR_GAIN_MAX_DB);
  const clutterCtx = prepareClutterContext(
    ctx.heart,
    ctx.tables,
    scene.heartPose,
    phase,
    ctx.flow.flowPeaks,
  );
  for (let si = 0; si < F; si++) {
    // Acoustic shadow (< DOPPLER_SHADOW_TRANSMISSION) was already gated above on raw transmission
    // `rel` (yielding relTrans[si] === 0); do not re-apply it after multiplying depthSnr * steerPow.
    if (!(relTrans[si]! > 0)) continue;
    const tId = tissue[si]!;
    const isBlood = tId === Tissue.Blood;
    const isClutter = tId === Tissue.Myocardium || tId === Tissue.Valve;
    let nearBlood = isBlood;
    if (!nearBlood) {
      const lo = Math.max(0, si - maxBloom);
      const hi = Math.min(F - 1, si + maxBloom);
      for (let k = lo; k <= hi; k++) {
        if (tissue[k] === Tissue.Blood) {
          nearBlood = true;
          break;
        }
      }
    }
    if (!nearBlood && !isClutter) continue;
    const r = (si + 0.5) * dr;
    const hx = ohx + dhx * r;
    const hy = ohy + dhy * r;
    const hz = ohz + dhz * r;
    if (nearBlood) {
      const bloodSt = isBlood
        ? lineSt[Math.min(S - 1, Math.floor(((si + 0.5) / F) * S))]
        : undefined;
      sampleFlow(ctx.flow, ctx.tables, scene.heartPose, phase, hx, hy, hz, flowSample, bloodSt);
      if (flowSample.present) {
        const vAxial = -(flowSample.vx * dhx + flowSample.vy * dhy + flowSample.vz * dhz);
        const vSq =
          flowSample.vx * flowSample.vx +
          flowSample.vy * flowSample.vy +
          flowSample.vz * flowSample.vz;
        const vPerp = Math.sqrt(Math.max(0, vSq - vAxial * vAxial));
        velocity[si] = vAxial;
        sigmaV[si] = colorSpectralWidthMps(vAxial, flowSample.dispersion, vPerp, r, flowSample.mixingWidthMps);
      }
    }
    if (isClutter) {
      const li = Math.min(S - 1, Math.floor(((si + 0.5) / F) * S));
      wallVelocity[si] = sampleClutterAxialVelocity(
        clutterCtx,
        ctx.heart,
        hx,
        hy,
        hz,
        tId,
        lineSt[li] ?? -1,
        dhx,
        dhy,
        dhz,
      );
    }
  }
  return { velocity, sigmaV, relTrans, powerHeadroom, wallVelocity, tissue };
}
