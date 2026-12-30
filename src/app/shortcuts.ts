import { useEffect } from 'react';
import { toggleModalityTarget } from '@/simulator/renderer/modality';
import type { ImagingModality } from '@/simulator/renderer/types';
import { autoOptimizeSpectralScale } from '@/ui/console/spectralAutoOpt';
import {
  cancelGuidedAutoMeasure,
  isGuidedAutoMeasureRunning,
} from '@/ui/display/autoMeasureOrchestrator';
import { minPointsToFinish } from '@/ui/display/measurementPreview';
import { pendingSession } from '@/ui/display/pendingSession';
import { nudgeActiveGain, quickBarGroupFor } from '@/ui/imageQuickBarModel';
import { captureCurrentStudyStill } from './studyCapture';
import { nextClassModeUi, useSimStore } from './store';
import { examClosed, modePolicy } from './modePolicy';

/**
 * Keyboard accelerators (spec 4.2). Every shortcut has a visible UI equivalent.
 * Q/E rotate · W/S pressure · arrows slide · Alt+arrows rock/tilt · Space freeze · C colour · M M-mode · P PW · X CW · 2 2D · T TDI · H hide/show torso
 * · O Auto · −/+ gain of the active mode · Enter / Backspace close a caliper trace / undo its last point. On a frozen image
 * ← → step the cine, probe and depth keys rest, and −/+ still adjust gain on 2D/M-mode/PW/CW/TDI (not Color/CMM or a closed exam). A `devOnly` row (R, review mode) acts only with the developer
 * tools on, so the sheet lists it only then.
 */
export const SHORTCUTS: { keys: string; action: string; devOnly?: boolean }[] = [
  { keys: 'Q / E', action: 'Rotar sonda −/+ 3° (Shift: 15°)' },
  { keys: '← → ↑ ↓', action: 'Deslizar sonda 2 mm (Shift: 1 cm) · congelada: cuadro ← →' },
  { keys: 'Alt + ← →', action: 'Rock −/+ 3°' },
  { keys: 'Alt + ↑ ↓', action: 'Tilt (abanico) +/− 3°' },
  { keys: 'W / S', action: 'Presión +/−' },
  { keys: 'Espacio', action: 'Congelar / reanudar' },
  { keys: 'K', action: 'Guardar captura en el estudio (Store)' },
  { keys: '2 · C · M · ⇧M · P · X · T', action: '2D · Color · modo M · CMM · PW · CW · TDI (repetir vuelve a 2D)' },
  { keys: '[ / ]', action: 'Profundidad −/+ 1 cm' },
  { keys: '- / +', action: 'Ganancia del modo activo −/+ 2 dB' },
  { keys: 'O', action: 'Auto (ganancia 2D / escala Doppler)' },
  { keys: 'H', action: 'Mostrar/ocultar torso 3D' },
  { keys: 'F', action: 'Modo clase / proyector (imagen maximizada y sala oscura)' },
  { keys: 'L', action: 'Mostrar/ocultar etiquetas anatómicas 2D' },
  { keys: 'R', action: 'Modo revisión: marcar la imagen para un informe', devOnly: true },
  { keys: 'Enter', action: 'Medición: cerrar el trazado' },
  { keys: 'Supr / Retroceso', action: 'Medición: deshacer el último punto' },
  { keys: '. / ,', action: 'Cine: cuadro siguiente/anterior (congelada)' },
  { keys: 'Esc', action: 'Cancelar la medición activa' },
  { keys: '?', action: 'Mostrar u ocultar esta lista de atajos' },
];

/** The rows a user can act on: the developer-only ones appear only with the developer tools on. */
export function visibleShortcuts(devTools: boolean): typeof SHORTCUTS {
  return SHORTCUTS.filter((s) => devTools || !s.devOnly);
}

/**
 * What the O key runs, as the quick bar's Auto button on the live image: Auto-Opt (gain and TGC) in 2D and M-mode,
 * Auto-Escala (scale and baseline) in PW, CW and TDI; nothing in Color or CMM, nor on a frozen image (a finished exam
 * stays frozen).
 */
export function autoKeyAction(modality: ImagingModality, frozen: boolean): 'image' | 'spectral' | null {
  if (frozen) return null;
  const group = quickBarGroupFor(modality);
  return group === 'bmode' ? 'image' : group === 'spectral' ? 'spectral' : null;
}

/**
 * The cine step of an arrow on a frozen image, the trackball of a scanner after Freeze: → the next frame and ← the
 * previous one, as «.» and «,», Shift five. None for ↑ ↓ or Alt, nor while a caliper has points placed: the frame would
 * change under them.
 */
export function frozenArrowStep(
  e: Pick<KeyboardEvent, 'key' | 'shiftKey' | 'altKey'>,
  pendingPoints: number,
): number | null {
  if (e.altKey || pendingPoints > 0) return null;
  const n = e.shiftKey ? 5 : 1;
  return e.key === 'ArrowRight' ? n : e.key === 'ArrowLeft' ? -n : null;
}

/**
 * The cine frame step of «.» (next) and «,» (previous) on a frozen image. Blocked while a
 * multi-point trace (VTI / Simpson) or caliper has pending points placed, so scrubbing never
 * destroys an in-progress trace.
 */
export function frozenCineStepKey(
  key: string,
  frozen: boolean,
  pendingPoints: number,
): -1 | 1 | null {
  if (!frozen || pendingPoints > 0) return null;
  return key === '.' ? 1 : key === ',' ? -1 : null;
}

/**
 * The acquisition knobs always dead on a frozen image: probe (arrows, Q E W S) and depth (`[`, `]`).
 */
const FROZEN_DEAD_KEYS = new Set([
  'q', 'Q', 'e', 'E', 'w', 'W', 's', 'S',
  'ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown',
  '[', ']',
]);

const GAIN_KEYS = new Set(['-', '+', '=']);

/**
 * Whether a key does nothing on a frozen image (after `frozenArrowStep` has taken the cine arrows).
 * Gain keys (`-`, `+`, `=`) repaint live on frozen 2D, M-mode, PW, CW, and TDI frames (`FrameCompositor.frozenGrey`
 * / spectral gain) and stay dead in Color and CMM (whose colour gain does not repaint a frozen frame) or when no
 * modality is given.
 */
export function frozenKeyDead(key: string, modality?: ImagingModality): boolean {
  if (FROZEN_DEAD_KEYS.has(key)) return true;
  if (GAIN_KEYS.has(key)) return modality === undefined || quickBarGroupFor(modality) === 'color';
  return false;
}

/** The pointer on the 3D navigator (decision 188): listed in the shortcuts sheet, one short line on the torso itself. */
export const TORSO_GESTURES: { keys: string; action: string }[] = [
  { keys: 'Arrastrar la piel', action: 'Deslizar la sonda' },
  { keys: 'Arrastrar el marcador · rueda', action: 'Rotar la sonda (Shift + rueda: 10°)' },
  { keys: 'Shift + arrastrar', action: 'Rock' },
  { keys: 'Alt + arrastrar', action: 'Tilt (abanico)' },
  { keys: 'Botón derecho + arrastrar', action: 'Orbitar la cámara' },
  { keys: 'Ctrl/⌘ + rueda', action: 'Acercar o alejar la cámara' },
];

/** Roles whose widgets move with the arrow keys (WAI-ARIA composite widgets and the slider). */
const ARROW_ROLES = new Set([
  'tab',
  'tablist',
  'slider',
  'radio',
  'radiogroup',
  'listbox',
  'option',
  'menu',
  'menuitem',
  'menuitemradio',
  'menuitemcheckbox',
  'spinbutton',
  'combobox',
  'tree',
  'treeitem',
  'grid',
  'gridcell',
]);
const ARROW_KEYS = new Set(['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown', 'Home', 'End']);
/** Input types pressed by Enter, as a button is. */
const BUTTON_INPUTS = new Set(['button', 'submit', 'reset', 'image']);

/** Modal dialogs that own keyboard input (excludes non-modal `[role="dialog"]` such as the Tutorial tour). */
export const MODAL_SELECTOR =
  'dialog[open], [role="dialog"][aria-modal="true"], [role="alertdialog"]';

/** While the shortcuts sheet is open, only Escape and `?` (without Ctrl/⌘/Alt) close it; every other shortcut is blocked. */
export function shortcutsSheetKeyAction(
  e: Pick<KeyboardEvent, 'key' | 'ctrlKey' | 'metaKey' | 'altKey'>,
): 'close' | 'ignore' {
  return (e.key === 'Escape' || e.key === '?') && !e.ctrlKey && !e.metaKey && !e.altKey
    ? 'close'
    : 'ignore';
}

/**
 * Whether the focused element handles this key itself, so the global shortcut must yield (decision 176): every key in a
 * text field, a select or an editable element; in a slider, a checkbox or another non-text input only the arrows, Home,
 * End and Page Up/Down (and Enter on an input button), so the letters and Esc reach the scanner again after a knob is
 * dragged; the arrows, Home and End in a tab or another composite widget; Enter on a button, a link or a summary. With
 * focus on a tab ArrowRight moved the probe. Space is not decided here: it is the freeze on the scanner's screen, but
 * where text is typed and on the checkboxes Space alone toggles (`freezeKeyApplies`). Alt+arrows are the probe's rock and
 * tilt, never a tab's: they reach the scanner from a focused tab.
 */
export function focusOwnsKey(target: EventTarget | null, key: string, altKey = false): boolean {
  const t = target as HTMLElement | null;
  if (!t || typeof t.tagName !== 'string') return false;
  if (t.closest?.(MODAL_SELECTOR)) return true;
  if (typesText(t)) return true;
  if (t.tagName === 'INPUT') {
    if (key === 'Enter') return BUTTON_INPUTS.has((t as HTMLInputElement).type);
    return ARROW_KEYS.has(key) || key === 'PageUp' || key === 'PageDown';
  }
  // a widget shown disabled handles no key: the rotation dial on a frozen image leaves ← → to the cine
  if (t.getAttribute('aria-disabled') === 'true') return false;
  const role = t.getAttribute('role');
  if (altKey && (role === 'tab' || role === 'tablist')) return false;
  if (role && ARROW_ROLES.has(role) && ARROW_KEYS.has(key)) return true;
  const pressable =
    t.tagName === 'BUTTON' || t.tagName === 'A' || t.tagName === 'SUMMARY' || role === 'button';
  return pressable && key === 'Enter';
}

/**
 * `onMouseDown` of a tab button: a click selects the tab without focusing it (as Safari does), so the arrows keep stepping
 * the cine or the probe instead of cycling the tabs. Keyboard users still reach the tab with Tab and move with the arrows.
 * The focus the click would have taken away goes too: a select picked just before kept Space and the arrows, and a tab
 * focused from the keyboard kept its ring once another was clicked.
 */
export function keepFocusOffTab(
  e: { preventDefault(): void },
  doc: { activeElement: unknown; body: unknown } | undefined = globalThis.document,
): void {
  e.preventDefault();
  const a = doc?.activeElement as { blur?: () => void } | null | undefined;
  if (a && a !== doc?.body && typeof a.blur === 'function') a.blur();
}

/** Input types that hold no typed text: Space on them is not a character (a slider, a checkbox, a button). */
const NON_TEXT_INPUTS = new Set([
  'range',
  'checkbox',
  'radio',
  'button',
  'submit',
  'reset',
  'color',
  'file',
  'image',
]);

/** Whether Space types into the focused element (a text field, a text area, an editable element) or opens a select. */
export function typesText(target: EventTarget | null): boolean {
  const t = target as HTMLElement | null;
  if (!t || typeof t.tagName !== 'string') return false;
  if (t.tagName === 'TEXTAREA' || t.tagName === 'SELECT' || t.isContentEditable) return true;
  return t.tagName === 'INPUT' && !NON_TEXT_INPUTS.has((t as HTMLInputElement).type);
}

/**
 * Whether Space is the only key that toggles the focused control: a native checkbox or radio button, or an element with
 * that role that is not a button (Enter presses a button, never a checkbox). Taken as the freeze, the impression sheet
 * of the report could not be filled from the keyboard, and it weighs 20 % of the exam.
 */
export function spaceToggles(target: EventTarget | null): boolean {
  const t = target as HTMLElement | null;
  if (!t || typeof t.tagName !== 'string') return false;
  if (t.tagName === 'INPUT') {
    const type = (t as HTMLInputElement).type;
    return type === 'checkbox' || type === 'radio';
  }
  const role = t.getAttribute('role');
  return t.tagName !== 'BUTTON' && (role === 'checkbox' || role === 'radio' || role === 'switch');
}

/** Whether Space, pressed on `target`, is the freeze: on the scanner's screen, away from modals, text and checkboxes. */
export function freezeKeyApplies(
  target: EventTarget | null,
  screen: string,
  shortcutsOpen = false,
): boolean {
  return (
    !shortcutsOpen &&
    screen === 'simulator' &&
    !(target as Element | null)?.closest?.(MODAL_SELECTOR) &&
    !typesText(target) &&
    !spaceToggles(target)
  );
}

/**
 * Whether a key press is one of the simulator's shortcuts. With ⌘, or with Ctrl alone, it is the browser's or the
 * system's (copy, zoom, print), except Ctrl/⌘ + Z in review mode: ⌘C switched to colour and resumed a frozen image, ⌘+
 * and ⌘− moved the gain. Alt with a letter or a digit is a menu accelerator (Alt+E opens the browser's menu on Windows).
 * But a character the keyboard writes with Option or AltGr — AltGr reaches the page as Ctrl+Alt — is that character:
 * on Spanish, German or French keyboards that is how «[» and «]» are typed. Alt also modifies the arrows (rock, tilt).
 * Off the scanner's screen only «?» and Esc act: the arrows moved a probe no one saw and kept the page from scrolling.
 */
export function shortcutApplies(
  e: Pick<KeyboardEvent, 'key' | 'ctrlKey' | 'metaKey' | 'altKey'>,
  screen: string,
): boolean {
  if (e.metaKey || (e.ctrlKey && !e.altKey))
    return screen === 'simulator' && (e.key === 'z' || e.key === 'Z');
  if (e.altKey && /^[a-z0-9]$/i.test(e.key)) return false;
  return screen === 'simulator' || e.key === '?' || e.key === 'Escape';
}

/**
 * Space freezes and resumes the scanner wherever the focus is on its screen (decision 244): a button, a tab, a slider,
 * the 3D torso, the console. One listener on the window, in the capture phase, so it runs before any other and is the
 * only one: it takes the default (the focused button is not pressed by the key) and stops the event there. Space stays
 * itself where text is typed, on a checkbox or a radio button, whose only key it is, and on the other screens, where
 * no image is in sight and Space scrolls the page. Holding the key toggles once.
 */
function useFreezeKey(): void {
  useEffect(() => {
    let taken = false;
    const isSpace = (e: KeyboardEvent) => e.key === ' ' || e.code === 'Space';
    const onDown = (e: KeyboardEvent) => {
      taken = false;
      if (!isSpace(e) || e.ctrlKey || e.metaKey || e.altKey || e.isComposing) return;
      const { screen, shortcutsOpen } = useSimStore.getState().ui;
      if (!freezeKeyApplies(e.target, screen, shortcutsOpen)) return;
      taken = true;
      e.preventDefault();
      e.stopPropagation();
      if (!e.repeat) useSimStore.getState().toggleFreeze();
    };
    // a button can also act on the release of Space: the release of a taken press is taken too
    const onUp = (e: KeyboardEvent) => {
      if (!taken || !isSpace(e)) return;
      taken = false;
      e.preventDefault();
    };
    window.addEventListener('keydown', onDown, true);
    window.addEventListener('keyup', onUp, true);
    return () => {
      window.removeEventListener('keydown', onDown, true);
      window.removeEventListener('keyup', onUp, true);
    };
  }, []);
}

/** Executes Escape priority order: running 1-click auto-measure first, then manual measurement/pointer/review state. */
export function handleEscapeShortcut(
  s: Pick<
    ReturnType<typeof useSimStore.getState>,
    | 'activeMeasurementId'
    | 'activeTool'
    | 'teachingPointerOn'
    | 'teachingArrows'
    | 'reviewLinkParentId'
    | 'reviewSelectedId'
    | 'setActiveMeasurement'
    | 'setActiveTool'
    | 'setTeachingPointer'
    | 'clearTeachingArrows'
    | 'armReviewLink'
    | 'selectReviewMarker'
  >,
): boolean {
  if (isGuidedAutoMeasureRunning()) {
    cancelGuidedAutoMeasure();
    return true;
  }
  if (s.activeMeasurementId) s.setActiveMeasurement(null);
  else if (s.activeTool !== 'none') s.setActiveTool('none');
  else if (s.teachingPointerOn) s.setTeachingPointer(false);
  else if (s.teachingArrows.length > 0) s.clearTeachingArrows();
  else if (s.reviewLinkParentId) s.armReviewLink(null);
  else if (s.reviewSelectedId) s.selectReviewMarker(null);
  else return false;
  return true;
}

export function useShortcuts(): void {
  useFreezeKey();
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.isComposing) return;
      const s = useSimStore.getState();
      if (s.ui.shortcutsOpen) {
        if (shortcutsSheetKeyAction(e) === 'close') {
          e.preventDefault();
          s.setUi({ shortcutsOpen: false });
        }
        return;
      }
      if (focusOwnsKey(e.target, e.key, e.altKey)) return;
      if (!shortcutApplies(e, s.ui.screen)) return;
      if (s.frozen) {
        // after Freeze ← → scroll the cine and probe/depth keys are dead; gain stays live on 2D/M/spectral unless the exam is closed
        const pending = s.activeTool !== 'none' ? pendingSession.getCount() : 0;
        const cine = frozenArrowStep(e, pending);
        if (cine !== null) s.setCineOffset(s.cineOffset + cine);
        if (cine !== null || frozenKeyDead(e.key, examClosed(s) ? undefined : s.modality)) {
          if (e.key.startsWith('Arrow')) e.preventDefault();
          return;
        }
      }
      const big = e.shiftKey;
      const step = big ? 1 : 0.2;
      const ang = big ? 15 : 3;
      switch (e.key) {
        case 'q':
        case 'Q':
          s.nudgeProbe({ rotationDeg: -ang });
          break;
        case 'e':
        case 'E':
          s.nudgeProbe({ rotationDeg: ang });
          break;
        case 'w':
        case 'W':
          s.nudgeProbe({ pressure: 0.1 });
          break;
        case 's':
        case 'S':
          s.nudgeProbe({ pressure: -0.1 });
          break;
        case 'ArrowLeft':
          e.preventDefault();
          if (e.altKey) s.nudgeProbe({ rockDeg: -3 });
          else s.nudgeProbe({ u: -step });
          break;
        case 'ArrowRight':
          e.preventDefault();
          if (e.altKey) s.nudgeProbe({ rockDeg: 3 });
          else s.nudgeProbe({ u: step });
          break;
        case 'ArrowUp':
          e.preventDefault();
          if (e.altKey) s.nudgeProbe({ tiltDeg: 3 });
          else s.nudgeProbe({ v: step });
          break;
        case 'ArrowDown':
          e.preventDefault();
          if (e.altKey) s.nudgeProbe({ tiltDeg: -3 });
          else s.nudgeProbe({ v: -step });
          break;
        case 'r':
        case 'R': {
          if (modePolicy(s.mode).devToolsAllowed && s.ui.devMode) {
            const on = !s.ui.reviewMode;
            s.setUi({ reviewMode: on, consoleTab: on ? 'revisar' : 'adquirir' });
          }
          break;
        }
        case '2':
          s.setModality('2d');
          break;
        case 'c':
        case 'C':
          s.setModality(toggleModalityTarget(s.modality, 'color'));
          break;
        case 'm':
        case 'M':
          s.setModality(toggleModalityTarget(s.modality, e.shiftKey ? 'cmm' : 'm-mode'));
          break;
        case 'p':
        case 'P':
          s.setModality(toggleModalityTarget(s.modality, 'pw'));
          break;
        case 'x':
        case 'X':
          s.setModality(toggleModalityTarget(s.modality, 'cw'));
          break;
        case 't':
        case 'T':
          s.setModality(toggleModalityTarget(s.modality, 'tdi'));
          break;
        case '[':
          s.setSettings({ depthCm: s.settings.depthCm - 1 });
          break;
        case ']':
          s.setSettings({ depthCm: s.settings.depthCm + 1 });
          break;
        case '-':
          if (!examClosed(s)) nudgeActiveGain(s, -1);
          break;
        case '+':
        case '=':
          if (!examClosed(s)) nudgeActiveGain(s, 1);
          break;
        case 'o':
        case 'O': {
          const auto = autoKeyAction(s.modality, s.frozen);
          if (auto === 'image') s.autoOptimize();
          else if (auto === 'spectral') void autoOptimizeSpectralScale();
          break;
        }
        case 'h':
        case 'H':
          if (!s.ui.minimal) s.setUi({ showTorso: !s.ui.showTorso });
          break;
        case 'f':
        case 'F':
          s.setUi(nextClassModeUi(s.ui));
          break;
        case 'l':
        case 'L':
          if (modePolicy(s.mode).hintsEnabled) {
            s.setUi({ imageAnatomyLabels: !s.ui.imageAnatomyLabels });
          }
          break;
        case 'k':
        case 'K':
          captureCurrentStudyStill();
          break;
        case '.':
        case ',': {
          const pending = s.activeTool !== 'none' ? pendingSession.getCount() : 0;
          const cineStep = frozenCineStepKey(e.key, s.frozen, pending);
          if (cineStep !== null) s.setCineOffset(s.cineOffset + cineStep);
          break;
        }
        case '?':
          s.setUi({ shortcutsOpen: !s.ui.shortcutsOpen });
          break;
        case 'Escape':
          handleEscapeShortcut(s);
          break;
        case 'Enter':
          if (
            s.activeTool !== 'none' &&
            pendingSession.getCount() >= minPointsToFinish(s.activeTool)
          ) {
            e.preventDefault();
            pendingSession.finish();
          } else return;
          break;
        case 'Delete':
        case 'Backspace':
          if (s.activeTool !== 'none' && pendingSession.getCount() > 0) {
            e.preventDefault();
            pendingSession.undo();
          } else if (s.ui.reviewMode && s.reviewSelectedId)
            s.removeReviewMarker(s.reviewSelectedId);
          else if (s.frozen && !e.repeat && !examClosed(s) && pendingSession.deleteKnot())
            e.preventDefault();
          else return;
          break;
        case 'z':
        case 'Z':
          if ((e.ctrlKey || e.metaKey) && s.ui.reviewMode && s.reviewUndo.length)
            s.undoReviewRemove();
          else return;
          break;
        default:
          return;
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, []);
}
