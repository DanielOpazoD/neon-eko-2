import { frameBus } from '@/app/frameBus';
import { useSimStore } from '@/app/store';
import {
  adaptSpectralWallFilterMps,
  type SpectralModality,
} from '@/simulator/doppler/spectral/spectralSettings';

/** Spectral Auto leaves a gain this close to 0 dB alone: the learner's own fine adjustment. */
export const SPECTRAL_AUTO_GAIN_KEEP_DB = 6;

/**
 * The spectral gain after Auto: 0 dB when the gain is more than 6 dB off, so the screen shows the envelope the
 * auto-trace measures (dim at −18 dB, mirror and background noise at +18 dB); a small offset is kept.
 */
export function autoSpectralGainDb(gainDb: number): number {
  return Math.abs(gainDb) > SPECTRAL_AUTO_GAIN_KEEP_DB ? 0 : gainDb;
}

/**
 * Queries the active spectral strip for the visible peak velocity envelope and applies an
 * optimal scale, baseline shift, and (for PW/TDI) carrier frequency in 1 click; a gain far from
 * 0 dB is reset with them (`autoSpectralGainDb`), in the same strip restart.
 * Returns `true` when an optimal scale was found and applied.
 */
export async function autoOptimizeSpectralScale(): Promise<boolean> {
  const res = await frameBus.request({ kind: 'autoStripScale', target: 'all' });
  const setup = res?.kind === 'autoStripScale' ? res.setup : null;
  if (!setup) return false;
  const st = useSimStore.getState();
  if (st.modality !== 'cw' && Math.abs(setup.frequencyMHz - st.settings.frequencyMHz) > 0.05) {
    st.setSettings({ frequencyMHz: setup.frequencyMHz });
  }
  const spectralMod: SpectralModality | null =
    st.modality === 'pw' || st.modality === 'cw' || st.modality === 'tdi' ? st.modality : null;
  const nextWf =
    spectralMod && setup.wallFilterMps !== undefined
      ? adaptSpectralWallFilterMps(
          spectralMod,
          setup.scaleMps,
          st.spectral.wallFilterMps,
          st.spectral.scaleMps,
        )
      : undefined;
  st.setSpectral({
    scaleMps: setup.scaleMps,
    baselineShiftMps: setup.baselineShiftMps,
    ...(nextWf !== undefined ? { wallFilterMps: nextWf } : {}),
    gainDb: autoSpectralGainDb(st.spectral.gainDb),
  });
  return true;
}
