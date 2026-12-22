import type { SimStore } from '@/app/store';

export interface CutMapStoreSlice {
  caseId: SimStore['caseId'];
  cinePlaying: SimStore['cinePlaying'];
  mode: SimStore['mode'];
  probe: SimStore['probe'];
  settings: Pick<SimStore['settings'], 'invertLR' | 'zoom'>;
  ui: Pick<SimStore['ui'], 'navLabels' | 'navSegments' | 'segmentModel' | 'selectedSegment'> & {
    navGray?: boolean;
  };
}

/**
 * Pure predicate for `CutMapView`'s store subscription: returns true only when a store mutation can change
 * the cut-map sector LUT, labels, segment coloring, probe rest-key or the zoomed image's window (the map itself
 * is always drawn at zoom 1, but a frozen frame must redraw its window). Ignores HUD/telemetry ticks (e.g.
 * `fpsUi`), gain/TGC/dynamic-range changes, cine scrubbing (not play/stop: a still frame names more landmarks), and unrelated navigator layer toggles.
 */
export function cutMapStoreChanged(prev: CutMapStoreSlice, next: CutMapStoreSlice): boolean {
  if (prev === next) return false;
  return (
    prev.caseId !== next.caseId ||
    prev.cinePlaying !== next.cinePlaying ||
    prev.mode !== next.mode ||
    prev.probe !== next.probe ||
    prev.settings.invertLR !== next.settings.invertLR ||
    prev.settings.zoom !== next.settings.zoom ||
    prev.ui.navLabels !== next.ui.navLabels ||
    prev.ui.navGray !== next.ui.navGray ||
    prev.ui.navSegments !== next.ui.navSegments ||
    prev.ui.segmentModel !== next.ui.segmentModel ||
    prev.ui.selectedSegment !== next.ui.selectedSegment
  );
}
