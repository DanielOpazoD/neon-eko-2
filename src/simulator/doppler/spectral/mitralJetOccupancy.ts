import { smoothstep } from '@/core/vec3';
import type { HeartPose } from '@/simulator/anatomy/heartModel';
import { Structure } from '@/simulator/anatomy/tissue';
import type { FlowFieldParams, FlowSample } from '../flow-primitives/flowField';
import { mitralRegurgitantOrigin } from '../flow-primitives/regurgitantJets';
import { cwOverlapWidthSq, sliceHalfWidthCm } from './scatteringModel';

/**
 * Fraction of the eccentric MR core intercepted by CW below the resolution of a
 * spatial tap. Power follows the instantaneous area fraction of the same
 * opening that feeds the vena contracta, PISA and regurgitant volume.
 */
export function cwMitralJetOccupancy(
  p: FlowFieldParams,
  hp: HeartPose,
  structure: Structure,
  hz: number,
  flow: FlowSample,
  depthCm: number,
  focusCm: number,
): number {
  const area = hp.state.mrEffectiveAreaCm2 ?? 0;
  if (
    !(p.heart.anatomy.mitral.prolapse > 0) ||
    !(p.mrEroCm2 > 0 && area > 0) ||
    p.enabled['mr-jet'] === false ||
    structure !== Structure.LaCavity ||
    flow.vz >= 0 ||
    hz > mitralRegurgitantOrigin(p, hp).z
  ) return 1;

  // The atrium can also contain systolic pulmonary venous reversal. Preserve
  // that slow return and the ventricular convergence upstream of the tips.
  const venous = Math.abs(p.pulmonaryVeins.sMps);
  const jetShare = venous > 0 ? smoothstep(venous, 2 * venous, -flow.vz) : 1;
  // Weight the instantaneous neck against the local split-aperture
  // footprint. Normalizing to a future maximum orifice could erase the
  // leading edge even when it already filled most of the pencil.
  const footprint = Math.PI * Math.sqrt(cwOverlapWidthSq(depthCm, focusCm)) * sliceHalfWidthCm(depthCm);
  return 1 - jetShare * footprint / (area + footprint);
}
