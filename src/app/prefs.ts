/**
 * The interface preferences kept across sessions in localStorage, with the type each must have.
 * One schema serves the save and the load: a key saved is a key read back, and anything else in
 * storage — an old or hand-edited entry, a value of the wrong type — is dropped key by key
 * instead of being spread into the store.
 */
const SEGMENT_MODELS = new Set(['LV_AHA17', 'LV_16'] as const);
const CONSOLE_TABS = new Set(['adquirir', 'imagen', 'doppler', 'medir', 'lab', 'revisar'] as const);
const NEURAL_STYLES = new Set(['vivid', 'epiq', 'pocus'] as const);
const NAV_CUT_MODES = new Set(['off', 'half', 'slab'] as const);

const isBool = (v: unknown): v is boolean => typeof v === 'boolean';
const isNavCutMode = (v: unknown): v is 'off' | 'half' | 'slab' =>
  typeof v === 'string' && NAV_CUT_MODES.has(v as 'off' | 'half' | 'slab');
const isSegmentModel = (v: unknown): v is 'LV_AHA17' | 'LV_16' =>
  typeof v === 'string' && SEGMENT_MODELS.has(v as 'LV_AHA17' | 'LV_16');
const isNeuralStyle = (v: unknown): v is 'vivid' | 'epiq' | 'pocus' =>
  typeof v === 'string' && NEURAL_STYLES.has(v as 'vivid' | 'epiq' | 'pocus');
const isConsoleTab = (
  v: unknown,
): v is 'adquirir' | 'imagen' | 'doppler' | 'medir' | 'lab' | 'revisar' =>
  typeof v === 'string' &&
  CONSOLE_TABS.has(v as 'adquirir' | 'imagen' | 'doppler' | 'medir' | 'lab' | 'revisar');

const PERSISTED = {
  showTorso: isBool,
  showSkeleton: isBool,
  showHints: isBool,
  showEcg: isBool,
  devMode: isBool,
  tutorialDone: isBool,
  showHud: isBool,
  navSkin: isBool,
  navHeart: isBool,
  navChambers: isBool,
  navValves: isBool,
  navVessels: isBool,
  navAxes: isBool,
  navCut: isBool,
  navCutMode: isNavCutMode,
  navWindows: isBool,
  navSplit: isBool,
  navLabels: isBool,
  navGray: isBool,
  navSegments: isBool,
  imageSegments: isBool,
  imageAnatomyLabels: isBool,
  imageAiSeg: isBool,
  imageStrain: isBool,
  neuralRealism: isBool,
  neuralStyle: isNeuralStyle,
  segmentsOpen: isBool,
  segmentModel: isSegmentModel,
  reviewFreezeOnMark: isBool,
  // the rail's collapsed state only once the user has chosen it; absent, it follows the width at load (uiSlice)
  railChoice: isBool,
  minimal: isBool,
  roomMode: isBool,
  consoleTab: isConsoleTab,
} as const;

type GuardType<T> = T extends (v: unknown) => v is infer U ? U : never;

export type PersistedPrefKey = keyof typeof PERSISTED;
export const PERSISTED_PREF_KEYS = Object.keys(PERSISTED) as PersistedPrefKey[];
export type PersistedPrefs = { [K in PersistedPrefKey]: GuardType<(typeof PERSISTED)[K]> };

/** The valid persisted keys of an unknown value parsed from storage; invalid or unknown keys are left out. */
export function parsePrefs(raw: unknown): Partial<PersistedPrefs> {
  if (typeof raw !== 'object' || raw === null || Array.isArray(raw)) return {};
  const src = raw as Record<string, unknown>;
  const out: Record<string, unknown> = {};
  for (const key of PERSISTED_PREF_KEYS) {
    const value = src[key];
    if (PERSISTED[key](value)) out[key] = value;
  }
  // before the choice was its own key, `railMini` saved the rail on every preference write. Its default was open, so
  // a saved `true` was always the user collapsing it; a saved `false` may be the default, and is left automatic
  if (out.railChoice === undefined && src.railMini === true) out.railChoice = true;
  if (out.navCutMode !== undefined) {
    out.navCut = out.navCutMode !== 'off';
  } else if (typeof out.navCut === 'boolean') {
    out.navCutMode = out.navCut ? 'half' : 'off';
  }
  return out as Partial<PersistedPrefs>;
}

/** The persisted subset of the full preferences, ready to serialise. */
export function pickPrefs(ui: { [K in PersistedPrefKey]?: PersistedPrefs[K] }): Partial<PersistedPrefs> {
  const out: Record<string, unknown> = {};
  for (const key of PERSISTED_PREF_KEYS) out[key] = ui[key];
  return out as Partial<PersistedPrefs>;
}

/**
 * Whether the rail starts collapsed: the user's own choice when there is one, otherwise collapsed only between 1001
 * and 1040 px, where the image sits beside the console only with the rail folded (a full rail leaves it 512 px wide).
 */
export function initialRailMini(persisted: { railChoice?: boolean }, narrowSideBySide: boolean): boolean {
  return persisted.railChoice ?? narrowSideBySide;
}
