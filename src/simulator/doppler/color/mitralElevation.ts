/** Short-axis planes do not integrate through the long axis into neighbouring chambers. */
export const MR_ELEV_MAX_ABS_NHZ = 0.65;

/** Outer sampling offset (cm) at the ventricular inlet and coaptation pocket. */
export function mrProximalElevationCm(central: boolean, sliceHalfCm = Infinity): number {
  return central ? Math.min(0.98, 3.6 * sliceHalfCm) : Math.min(0.85, 3 * sliceHalfCm);
}
