import { frameBus } from '@/app/frameBus';
import { useSimStore } from '@/app/store';

/**
 * Queries the active spectral strip for the visible peak velocity envelope and applies an
 * optimal scale, baseline shift, and (for PW/TDI) carrier frequency in 1 click.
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
  st.setSpectral({
    scaleMps: setup.scaleMps,
    baselineShiftMps: setup.baselineShiftMps,
  });
  return true;
}
