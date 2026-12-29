import { depthLimitedPulsedAcquisition } from '@/simulator/doppler/spectral/spectralSettings';
import { clampColorBox, clampCursorTheta, clampGateDepth } from '@/simulator/renderer/beamGeometry';
import { DUPLEX_BMODE_SHARE, pulsedAcquisition } from '@/simulator/renderer/pulseTiming';
import type { SimInput } from './protocol';

type AcquisitionInput = Pick<
  SimInput,
  'settings' | 'color' | 'spectral' | 'modality' | 'gateDepthCm'
> & Partial<Pick<SimInput, 'cursorThetaRad'>>;

/** Shared by the console store and the headless/worker boundary. No UI-only physics. */
export function acquisitionLimits(input: AcquisitionInput) {
  const { settings, spectral } = input;
  const sectorRad = settings.sectorDeg * Math.PI / 180;
  const gateDepthCm = clampGateDepth(input.gateDepthCm, settings.depthCm);
  const colorBox = clampColorBox(input.color, sectorRad, settings.depthCm);
  const hprf = input.modality === 'pw' && Boolean(spectral.hprf);
  const specAcq = depthLimitedPulsedAcquisition(
    gateDepthCm,
    spectral.gateLengthCm,
    settings.frequencyMHz,
    spectral.scaleMps,
    1 - DUPLEX_BMODE_SHARE,
    hprf,
  );
  return {
    cursorThetaRad: input.cursorThetaRad === undefined ? undefined : clampCursorTheta(input.cursorThetaRad, sectorRad),
    gateDepthCm,
    colorBox,
    color: pulsedAcquisition(
      input.modality === 'cmm' ? settings.depthCm : colorBox.boxRMaxCm,
      settings.frequencyMHz,
      colorBox.scaleMps,
    ),
    spectral: {
      scaleMps: specAcq.effectiveScaleMps,
      maxScaleMps: specAcq.maxScaleMps,
      prfHz: specAcq.prfHz,
      maxPrfHz: specAcq.maxPrfHz,
      hprfActive: specAcq.hprfActive,
      ghostDepthsCm: specAcq.ghostDepthsCm,
    },
  };
}

function clampBaselineShift(baselineShiftMps: number, scaleMps: number): number {
  const maxShift = 0.85 * Math.max(0.01, scaleMps);
  return Math.max(-maxShift, Math.min(maxShift, baselineShiftMps));
}

/**
 * The input as it can be acquired: the ray, gate and ROI within the sector, scales and baselines within the PRF.
 * The colour wall filter is kept as asked: what filters is that request bounded to what the packet allows at the
 * acquired Nyquist, by each consumer (`colorWallFilterCutoffMps`). Bounded here, it went back to the store and stayed
 * lowered after any drop of Nyquist (a lower scale, a deeper box, CMM at depth).
 */
export function constrainAcquisition<T extends AcquisitionInput>(input: T): T {
  const limits = acquisitionLimits(input);
  const pulsed = input.modality === 'pw' || input.modality === 'tdi';
  const colorScale = limits.color.scaleMps;
  const colorShift = clampBaselineShift(input.color.baselineShiftMps, colorScale);
  const spectralScale = pulsed ? limits.spectral.scaleMps : input.spectral.scaleMps;
  const spectralShift = clampBaselineShift(input.spectral.baselineShiftMps, spectralScale);
  return {
    ...input,
    ...(limits.cursorThetaRad === undefined ? {} : { cursorThetaRad: limits.cursorThetaRad }),
    gateDepthCm: limits.gateDepthCm,
    color:
      colorScale === input.color.scaleMps && colorShift === input.color.baselineShiftMps
        ? limits.colorBox
        : { ...limits.colorBox, scaleMps: colorScale, baselineShiftMps: colorShift },
    spectral:
      spectralScale === input.spectral.scaleMps &&
      spectralShift === input.spectral.baselineShiftMps
        ? input.spectral
        : { ...input.spectral, scaleMps: spectralScale, baselineShiftMps: spectralShift },
  };
}
