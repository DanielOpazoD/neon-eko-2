import type { ColorSettings } from '@/simulator/doppler/color/colorDoppler';
import { depthLimitedPulsedAcquisition } from '@/simulator/doppler/spectral/scatteringModel';
import type { SpectralSettings } from '@/simulator/doppler/spectral/spectrum';
import { pulsedAcquisition } from '@/simulator/renderer/pulseTiming';
import type { ImagingModality } from '@/simulator/renderer/types';

/** Calibration snapshot belonging to the stored strip signal, independent of pending console input. */
export interface AcquiredStripCalibration {
  modality: ImagingModality;
  spectral: SpectralSettings;
  color: ColorSettings;
  depthCm: number;
  gateDepthCm: number;
  frequencyMHz: number;
  aliasing: boolean;
}

/** Resolve effective spectral Nyquist scale and clamped baseline shift for an acquired strip calibration. */
export function effectiveSpectralSettings(acquired: AcquiredStripCalibration): SpectralSettings {
  const hprf = acquired.modality === 'pw' && Boolean(acquired.spectral.hprf);
  const scaleMps = acquired.aliasing
    ? depthLimitedPulsedAcquisition(
        acquired.gateDepthCm,
        acquired.spectral.gateLengthCm,
        acquired.frequencyMHz,
        acquired.spectral.scaleMps,
        undefined,
        hprf,
      ).effectiveScaleMps
    : acquired.spectral.scaleMps;
  const maxShift = 0.85 * Math.max(0.01, scaleMps);
  const baselineShiftMps = Math.max(-maxShift, Math.min(maxShift, acquired.spectral.baselineShiftMps));
  return scaleMps !== acquired.spectral.scaleMps ||
    baselineShiftMps !== acquired.spectral.baselineShiftMps
    ? { ...acquired.spectral, scaleMps, baselineShiftMps }
    : acquired.spectral;
}

/** Resolve effective color M-mode Nyquist scale and clamped baseline shift for an acquired strip calibration. */
export function effectiveColorSettings(acquired: AcquiredStripCalibration): ColorSettings {
  const scaleMps = pulsedAcquisition(
    acquired.depthCm,
    acquired.frequencyMHz,
    acquired.color.scaleMps,
  ).scaleMps;
  const maxShift = 0.85 * Math.max(0.01, scaleMps);
  const baselineShiftMps = Math.max(-maxShift, Math.min(maxShift, acquired.color.baselineShiftMps));
  return scaleMps !== acquired.color.scaleMps ||
    baselineShiftMps !== acquired.color.baselineShiftMps
    ? { ...acquired.color, scaleMps, baselineShiftMps }
    : acquired.color;
}
