import { create } from 'zustand';
import type { SimOutput } from '@/simulator/core/protocol';
import { examClosed } from '../modePolicy';
import { initialRailMini } from '../prefs';
import { loadPrefs, savePrefs } from './helpers';
import type { SimSliceCreator, UiSlice } from './types';

/** Upper bound on ephemeral teaching arrows drawn on a single frozen frame. */
export const MAX_TEACHING_ARROWS = 5;
let teachingArrowSeq = 0;

export type StructureHoverSource = 'cut' | 'image' | 'heart';

/**
 * The structure under the pointer, on the cut map or on the image. Pointed at on the map, the image outlines it
 * (decision 202); pointed at on the image, the map lights it and names it, and the image stays clean. `bone` is the
 * rib, sternum or spine whose shadow the pointed sample lies in (`boneShadowAt`), 0 when none: the map's hover line says so.
 */
export const useStructureHover = create<{
  id: number | null;
  source: StructureHoverSource | null;
  bone: number;
  setHover: (id: number | null, source: StructureHoverSource, bone?: number) => void;
}>((set, get) => ({
  id: null,
  source: null,
  bone: 0,
  setHover: (id, source, bone = 0) => {
    const cur = get();
    // leaving one view clears only that view's hover, as `useSegmentHover`
    if (id === null && cur.source !== null && cur.source !== source) return;
    const next = id === null ? null : source;
    const shade = id === null ? 0 : bone;
    if (cur.id !== id || cur.source !== next || cur.bone !== shade) set({ id, source: next, bone: shade });
  },
}));

/** The structure the image outlines: one pointed at on the cut map or directly on the 3D heart. */
export function outlinedStructure(s: { id: number | null; source: StructureHoverSource | null }): number | null {
  return s.source === 'cut' || s.source === 'heart' ? s.id : null;
}

/**
 * The LV segment under the pointer, wherever it is — the image, the cut map, the 3D heart or the polar map — so the
 * others highlight it too (decision 153). Its own store: it changes as the mouse moves and is never persisted.
 */
export const useSegmentHover = create<{
  id: number | null;
  source: 'image' | 'cut' | 'heart' | 'polar' | null;
  setHover: (id: number | null, source: 'image' | 'cut' | 'heart' | 'polar' | null) => void;
}>((set, get) => ({
  id: null,
  source: null,
  setHover: (id, source) => {
    const cur = get();
    // leaving one view clears only that view's hover, so a late mouseleave does not undo another view's
    if (id === null && cur.source !== null && cur.source !== source) return;
    if (cur.id !== id || cur.source !== (id === null ? null : source))
      set({ id, source: id === null ? null : source });
  },
}));

/**
 * How the short-axis cut on the image sits against the polar map (decision 181): the angle of the map (degrees from
 * anterior, counter-clockwise toward the septum) that the top of the image shows, and whether the RV insertions are
 * marked on the image. Null and false when the segment layer is off or the cut is not a short axis.
 */
export const useSegmentOrientation = create<{
  upDeg: number | null;
  insertions: boolean;
  set: (upDeg: number | null, insertions: boolean) => void;
}>((set, get) => ({
  upDeg: null,
  insertions: false,
  set: (upDeg, insertions) => {
    const cur = get();
    const up = upDeg === null ? null : Math.round(upDeg);
    if (cur.upDeg !== up || cur.insertions !== insertions) set({ upDeg: up, insertions });
  },
}));

/** HUD (per-frame light state) lives in its own store so the console does not re-render per frame. */
/** What the last «Guardar imagen» did, button or K alike: the store button shows it briefly (`flashStore`). */
export interface StoreFlash {
  result: 'saved' | 'duplicate' | 'full';
  at: number;
  /** The session it belongs to: a store just before a case change must not flash on the new, empty study. */
  epoch: number;
}

export const useHudStore = create<{
  hud: SimOutput | null;
  setHud: (h: SimOutput | null) => void;
  storeFlash: StoreFlash | null;
  setStoreFlash: (f: StoreFlash | null) => void;
}>((set) => ({
  hud: null,
  setHud: (h) => set({ hud: h }),
  storeFlash: null,
  setStoreFlash: (f) => set({ storeFlash: f }),
}));

function devModeQueryParam(): boolean {
  if (typeof window === 'undefined') return false;
  try {
    return new URLSearchParams(window.location.search).get('dev') === '1';
  } catch {
    return false;
  }
}

/** Whether the window is 1001–1040 px wide, where the rail starts collapsed unless the user chose (initialRailMini). */
function narrowSideBySide(): boolean {
  if (typeof window === 'undefined' || typeof window.matchMedia !== 'function') return false;
  return window.matchMedia('(min-width: 1001px) and (max-width: 1040px)').matches;
}

export const createUiSlice: SimSliceCreator<UiSlice> = (set) => {
  const persisted = loadPrefs();
  const devFromUrl = devModeQueryParam();
  const initialDevMode = devFromUrl || persisted.devMode === true;
  const initialTab =
    !initialDevMode && (persisted.consoleTab === 'lab' || persisted.consoleTab === 'revisar')
      ? 'adquirir'
      : persisted.consoleTab ?? 'adquirir';
  return {
    ui: {
      showTorso: true,
      showSkeleton: true,
      navSkin: true,
      navHeart: true,
      navChambers: true,
      navValves: true,
      navVessels: true,
      navAxes: true,
      navCut: false,
      navCutMode: 'off',
      navWindows: true,
      navSplit: true,
      navLabels: true,
      navGray: false,
      navSegments: false,
      imageSegments: false,
      imageAnatomyLabels: false,
      imageAiSeg: false,
      imageStrain: false,
      neuralRealism: false,
      neuralStyle: 'vivid',
      segmentsOpen: false,
      segmentModel: 'LV_AHA17',
      selectedSegment: null,
      guidanceOpen: false,
      shortcutsOpen: false,
      showHints: true,
      reviewFreezeOnMark: true,
      reviewTool: 'point',
      showEcg: true,
      tutorialDone: true,
      showHud: true,
      minimal: false,
      roomMode: false,
      screen: 'simulator',
      ...persisted,
      railMini: initialRailMini(persisted, narrowSideBySide()),
      devMode: initialDevMode,
      devPanel: initialDevMode ? (persisted.devPanel ?? false) : false,
      showPhysics: initialDevMode ? (persisted.showPhysics ?? false) : false,
      reviewMode: initialDevMode ? (persisted.reviewMode ?? false) : false,
      consoleTab: initialTab,
    },
    phaseMarks: null,
    lvLengthCm: null,
    error: null,
    workerMode: 'starting',
    navigatorReady: false,
    fpsUi: 0,
    teachingPointerOn: false,
    teachingArrows: [],

    setUi: (u) =>
      set((s) => {
        const ui = { ...s.ui, ...u };
        if (u.navCutMode !== undefined) {
          ui.navCut = u.navCutMode !== 'off';
        } else if (u.navCut !== undefined) {
          ui.navCutMode = u.navCut ? (s.ui.navCutMode === 'slab' ? 'slab' : 'half') : 'off';
        }
        if (u.devMode === false) {
          ui.devPanel = false;
          ui.showPhysics = false;
          ui.reviewMode = false;
          if (ui.consoleTab === 'lab' || ui.consoleTab === 'revisar') {
            ui.consoleTab = 'adquirir';
          }
        }
        savePrefs(ui);
        return u.reviewMode && ui.reviewMode
          ? {
              ui,
              cinePlaying: false,
              teachingPointerOn: false,
              activeTool: 'none' as const,
              activeMeasurementId: null,
            }
          : { ui };
      }),
    setCycleInfo: (marks, lvLengthCm) => set({ phaseMarks: marks, lvLengthCm }),
    setError: (e) => set({ error: e }),
    setWorkerMode: (m) => set({ workerMode: m }),
    setNavigatorReady: (ready) => set({ navigatorReady: ready }),
    setFpsUi: (f) => set({ fpsUi: f }),
    setTeachingPointer: (on) =>
      set((s) => {
        if (!on) return s.teachingPointerOn ? { teachingPointerOn: false } : s;
        if (!s.frozen || examClosed(s) || s.mode === 'exam') return s;
        return {
          teachingPointerOn: true,
          activeTool: 'none',
          activeMeasurementId: null,
          cinePlaying: false,
        };
      }),
    addTeachingArrow: (arrow) =>
      set((s) => {
        if (!s.frozen || examClosed(s) || s.mode === 'exam') return s;
        const next = [...s.teachingArrows, { ...arrow, id: `ta-${++teachingArrowSeq}` }];
        return {
          teachingArrows:
            next.length > MAX_TEACHING_ARROWS
              ? next.slice(next.length - MAX_TEACHING_ARROWS)
              : next,
        };
      }),
    clearTeachingArrows: () =>
      set((s) => (s.teachingArrows.length ? { teachingArrows: [] } : s)),
  };
};
