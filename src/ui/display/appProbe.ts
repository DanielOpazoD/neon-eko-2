import { useSimStore } from '@/app/store';
import type { ProbeControl } from '@/simulator/probe/pose';

/**
 * Views the app has aimed the probe at count as reached with their preset for the session, as `startPresetView` marks
 * them: a button never completes a view task by hand (decision 174), and «Abrir tarea» frees them.
 */
export function markAppViews(views: readonly string[]): void {
  useSimStore.setState((s) => {
    const added = views.filter((v) => !s.presetViews.includes(v));
    return added.length ? { presetViews: [...s.presetViews, ...added] } : s;
  });
}

/** Puts the probe at a pose the app computed, without the preset animation, and marks the views it aims at. */
export function placeAppProbe(probe: ProbeControl, views: readonly string[], targetViewId?: string | null): void {
  markAppViews(views);
  useSimStore.setState({ probe, presetAnim: null, ...(targetViewId !== undefined ? { targetViewId } : {}) });
}
