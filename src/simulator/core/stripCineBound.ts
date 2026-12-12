import type { CineBuffer, CineFrame } from './cineBuffer';

/**
 * The strip time a frozen strip can show: its acquisition and the instant its oldest sweep starts (the instants after
 * it; at it, the time wraps to the sweep's newest column).
 */
export interface StripCoverage {
  acquisitionId: number;
  startS: number;
}

/**
 * The cine frames a frozen Doppler or M-mode strip can be reviewed on: those of the strip's current acquisition whose
 * instant lies on the strip. Null when the newest frame is not a strip frame (2D, colour), or no strip is stored.
 */
export function stripCineFrame(
  cine: CineBuffer,
  coverage: StripCoverage | null,
): ((frame: CineFrame) => boolean) | null {
  const newest = cine.newest;
  if (!coverage || !newest || newest.acquisition.stripAcquisitionId === null) return null;
  return (f) =>
    f.acquisition.stripAcquisitionId === coverage.acquisitionId && f.timeS > coverage.startS + 1e-6;
}

/**
 * The oldest cine offset reviewable over a frozen strip (`SimOutput.cineFirst`), or undefined outside a strip. The
 * 2D cine holds 4.7–7.4 s and the sweep 1–4 s: frozen PW at 50 mm/s, 60 of 96 frames lay before the strip, where the
 * ECG playhead stood clamped at the sweep marker, and an M-line move left frames of the earlier acquisition, which
 * show no strip at all. The cine controls, the Play loop and the TD/TS search stay within it.
 */
export function stripCineFirst(cine: CineBuffer, coverage: StripCoverage | null): number | undefined {
  const onStrip = stripCineFrame(cine, coverage);
  return (onStrip && cine.newestRunStart(onStrip)) ?? undefined;
}
