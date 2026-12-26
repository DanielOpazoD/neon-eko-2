import { smoothstep } from '@/core/vec3';
import type { HeartPose } from '@/simulator/anatomy/heartModel';
import { Structure } from '@/simulator/anatomy/tissue';
import type { FlowFieldParams, FlowSample } from '../flow-primitives/flowField';
import { mitralRegurgitantOrigin } from '../flow-primitives/regurgitantJets';

/**
 * Fraction of the eccentric MR core intercepted by CW below the resolution of a
 * spatial tap. Model the exposed radius of the billowing scallop as a residual
 * holosystolic part plus a part recruited with ventricular shortening. Power
 * follows the exposed area. This is a filling-factor approximation only. The
 * pressure velocity, EROA, integrated regurgitant volume and Color stay shared.
 */
export function cwMitralJetOccupancy(
  p: FlowFieldParams,
  hp: HeartPose,
  structure: Structure,
  hz: number,
  flow: FlowSample,
): number {
  const prolapse = p.heart.anatomy.mitral.prolapse;
  if (
    !(prolapse > 0) ||
    (hp.state.mrEffectiveAreaCm2 ?? 0) <= 0 ||
    p.enabled['mr-jet'] === false ||
    structure !== Structure.LaCavity ||
    flow.vz >= 0 ||
    hz > mitralRegurgitantOrigin(p, hp).z
  ) return 1;

  // The atrium can also contain systolic pulmonary venous reversal. Preserve
  // that slow return and the ventricular convergence upstream of the tips.
  const venous = Math.abs(p.pulmonaryVeins.sMps);
  const jetShare = venous > 0 ? smoothstep(venous, 2 * venous, -flow.vz) : 1;
  const radius = 1 - prolapse * (1 - smoothstep(0, 1, hp.state.contraction));
  return 1 - jetShare * (1 - radius * radius);
}
