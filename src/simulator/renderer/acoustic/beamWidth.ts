/**
 * Phased-array lateral and elevational beam half-width geometry shared between acoustic image
 * formation (`acoustics.ts`) and output/safety calculations (`acousticOutput.ts`).
 */
export const FOCUS_HALF_APERTURE_MM = 7;
export const FOCUS_HALF_ELEVATION_MM = 6.5;
export const FOCUS_WAIST_LATERAL_MM = 2;
export const FOCUS_WAIST_ELEVATION_MM = 2;
/**
 * Depth (cm) of the elevation focus (decision 252). A one-dimensional phased array steers and focuses only in the image
 * plane; across it the slice is focused by the cylindrical lens on the face, at one depth whatever the console's
 * transmit focus.
 */
export const ELEVATION_FOCUS_CM = 9;

/** Lateral half-width of the transmit beam at depth r (cm): the aperture tapering to the waist at the focus. */
export function beamHalfWidthCm(rCm: number, focusCm: number): number {
  const taper = 1 - rCm / Math.max(1, focusCm);
  return (
    Math.sqrt(
      FOCUS_HALF_APERTURE_MM * FOCUS_HALF_APERTURE_MM * taper * taper +
        FOCUS_WAIST_LATERAL_MM * FOCUS_WAIST_LATERAL_MM,
    ) / 10
  );
}

/**
 * Elevational slice half-width (cm) at depth r: smooth hyperbolic profile of the fixed cylindrical lens
 * tapering from FOCUS_HALF_ELEVATION_MM at the face to FOCUS_WAIST_ELEVATION_MM at ELEVATION_FOCUS_CM
 * (unified with `focusingGain`, decisions 48 and 252).
 */
export function sliceHalfWidthCm(rCm: number): number {
  const taper = 1 - rCm / ELEVATION_FOCUS_CM;
  return (
    Math.sqrt(
      FOCUS_HALF_ELEVATION_MM * FOCUS_HALF_ELEVATION_MM * taper * taper +
        FOCUS_WAIST_ELEVATION_MM * FOCUS_WAIST_ELEVATION_MM,
    ) / 10
  );
}
