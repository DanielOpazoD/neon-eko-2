import type { Measurement } from '@/simulator/measurements/types';

/** Figures shown to the learner, formatted the same everywhere (decision 201). */

/** A transducer frequency: one decimal when that is exact («2.5 MHz»), two otherwise («2.25 MHz»). */
export function formatMHz(mhz: number): string {
  return `${Number.isInteger(Math.round(mhz * 1000) / 100) ? mhz.toFixed(1) : mhz.toFixed(2)} MHz`;
}

/** Area of the visible atrial contour and its single-plane disc volume. */
export function formatAtrialSize(areaCm2: number | null | undefined, volumeMl: number): string {
  const volume = volumeMl.toFixed(0) + ' mL';
  if (areaCm2 == null) return volume;
  return areaCm2.toFixed(1).replace('.', ',') + ' cm² · ' + volume;
}

/** An acoustic output index (MI, TIS, TIB) as scanners print it: one decimal (decision 361). */
export function formatOutputIndex(x: number): string {
  return x.toFixed(1);
}

/**
 * A transmit power re the full drive as the console prints it (decision 361): «0 dB», «−6 dB», with a true minus sign.
 * Rounded to 0.1 dB so float noise never prints; −0 prints as 0.
 */
export function formatPowerDb(db: number): string {
  const v = Math.round(db * 10) / 10;
  return v === 0 ? '0 dB' : `${v < 0 ? '−' : '+'}${Math.abs(v)} dB`;
}

/** Use the planimetered area for historical RV contour IDs on every display,
 * including the study list, captured image and live caliper chip. */
export function measurementValueText(
  m: Pick<Measurement, 'kind' | 'value' | 'units' | 'measurementId' | 'derived'>,
): string {
  if (m.measurementId === 'rv-edv' || m.measurementId === 'rv-esv') {
    const area = m.derived?.areaCm2;
    return area !== undefined && Number.isFinite(area) && area > 0 ? `${area.toFixed(1)} cm²` : '—';
  }
  const decimals =
    m.kind === 'time' || m.kind === 'volume' ? 0 : m.kind === 'area' || m.kind === 'vti' || m.units === 'cm/s' ? 1 : 2;
  return `${m.value.toFixed(decimals)} ${m.units}`;
}
