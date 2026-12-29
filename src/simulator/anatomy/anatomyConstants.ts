/**
 * Lightweight shared anatomical geometry constants decoupled from the heavy 3D anatomy engines
 * (`thoraxModel.ts`, `aorticValve.ts`, `lvWall.ts`).
 */

/**
 * Posterior shift ratio applied to the heart and posterior column when a pericardial effusion
 * expands the parietal sac (`thoraxModel.ts`).
 */
export const EFFUSION_POSTERIOR_SHIFT_RATIO = 0.58;

export function effusionPosteriorShiftCm(effusionCm: number): number {
  return Math.max(0, effusionCm) * EFFUSION_POSTERIOR_SHIFT_RATIO;
}

/** Thickness of the aortic root wall (cm), outside its lumen radius `rootRadiusAt`. */
export const AORTIC_ROOT_WALL_CM = 0.2;

/** Shared PLAX caliper level in this model, in cm below the end-diastolic mitral annulus. */
export const PLAX_EDD_Z_CM = 2.0;
