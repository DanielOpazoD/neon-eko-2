import { useSimStore } from '@/app/store';
import type { ProbeControl } from '@/simulator/probe/pose';

/** Puts the probe at a pose the app computed, without the preset animation. */
export function placeAppProbe(probe: ProbeControl, _views?: readonly string[], targetViewId?: string | null): void {
  useSimStore.setState({ probe, presetAnim: null, a5cFramedPreset: null, trCwPreset: null, pwAlignPreset: null, ...(targetViewId !== undefined ? { targetViewId } : {}) });
}
