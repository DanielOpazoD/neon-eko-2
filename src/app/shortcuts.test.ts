import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import {
  autoKeyAction,
  focusOwnsKey,
  handleEscapeShortcut,
  keepFocusOffTab,
  freezeKeyApplies,
  frozenArrowStep,
  frozenCineStepKey,
  frozenKeyDead,
  MODAL_SELECTOR,
  SHORTCUTS,
  shortcutApplies,
  shortcutsSheetKeyAction,
  spaceToggles,
  typesText,
  visibleShortcuts,
} from './shortcuts';
import {
  cancelGuidedAutoMeasure,
  isGuidedAutoMeasureRunning,
  runGuidedAutoMeasure,
} from '@/ui/display/autoMeasureOrchestrator';
import { useSimStore } from './store';

/** A focus target as the handlers read it: tag, input type, role, aria-disabled and editability. */
function el(
  tagName: string,
  attrs: { type?: string; role?: string; ariaDisabled?: string; editable?: boolean } = {},
): EventTarget {
  return {
    tagName,
    type: attrs.type,
    isContentEditable: attrs.editable ?? false,
    getAttribute: (k: string) =>
      k === 'role' ? (attrs.role ?? null) : k === 'aria-disabled' ? (attrs.ariaDisabled ?? null) : null,
  } as unknown as EventTarget;
}

const key = (k: string, mods: { ctrl?: boolean; meta?: boolean; alt?: boolean } = {}) => ({
  key: k,
  ctrlKey: mods.ctrl ?? false,
  metaKey: mods.meta ?? false,
  altKey: mods.alt ?? false,
});

const closestMatches = (...matched: string[]) => ({
  closest: (selector: string) =>
    selector.split(',').some((clause) => matched.includes(clause.trim())) ? {} : null,
});

describe('keyboard shortcuts', () => {
  it('leaves Space, Escape and probe controls to open modals and alertdialogs, without blocking non-modal dialogs', () => {
    for (const modalClause of ['dialog[open]', '[role="dialog"][aria-modal="true"]', '[role="alertdialog"]']) {
      const button = Object.assign(el('BUTTON'), closestMatches(modalClause));
      assert.equal(freezeKeyApplies(button, 'simulator'), false, `${modalClause} blocks Space freeze`);
      for (const k of ['Escape', 'ArrowLeft', 'c']) {
        assert.equal(focusOwnsKey(button, k), true, `${modalClause} owns ${k}`);
      }
    }
    // Non-modal Tutorial uses role="dialog" without aria-modal="true" and must NOT block scanner shortcuts
    assert.ok(!MODAL_SELECTOR.split(',').some((c) => c.trim() === '[role="dialog"]'));
    const tutorialBtn = Object.assign(el('BUTTON'), closestMatches('[role="dialog"]'));
    assert.equal(freezeKeyApplies(tutorialBtn, 'simulator'), true, 'non-modal Tutorial leaves Space freeze active');
    assert.equal(focusOwnsKey(tutorialBtn, 'c'), false, 'non-modal Tutorial leaves scanner letters active');
    assert.equal(focusOwnsKey(tutorialBtn, 'Enter'), true, 'button inside Tutorial still presses with Enter');
  });

  it('closes ShortcutsDialog on plain Escape or ? while blocking Space freeze and all other scanner keys', () => {
    // Even with focus on document.body (outside the dialog), shortcutsOpen blocks Space freeze
    assert.equal(freezeKeyApplies(el('BODY'), 'simulator', true), false);
    assert.equal(freezeKeyApplies(el('BUTTON'), 'simulator', true), false);
    assert.equal(freezeKeyApplies(el('BODY'), 'simulator', false), true);

    assert.equal(shortcutsSheetKeyAction(key('Escape')), 'close');
    assert.equal(shortcutsSheetKeyAction(key('?')), 'close');
    assert.equal(shortcutsSheetKeyAction(key('Escape', { ctrl: true })), 'ignore');
    assert.equal(shortcutsSheetKeyAction(key('?', { meta: true })), 'ignore');
    assert.equal(shortcutsSheetKeyAction(key('?', { alt: true })), 'ignore');
    for (const k of ['c', 'p', '2', 'ArrowLeft', 'Enter', ' ', 'q', '-', '+']) {
      assert.equal(shortcutsSheetKeyAction(key(k)), 'ignore', `${k} stays blocked while shortcuts sheet is open`);
    }
  });
  it('leaves Space to text fields and to the checkboxes and radios it alone toggles', () => {
    assert.equal(typesText(el('INPUT', { type: 'text' })), true);
    assert.equal(typesText(el('INPUT', { type: 'checkbox' })), false);
    assert.equal(spaceToggles(el('INPUT', { type: 'checkbox' })), true);
    assert.equal(spaceToggles(el('INPUT', { type: 'radio' })), true);
    assert.equal(spaceToggles(el('DIV', { role: 'checkbox' })), true);
    // a button is pressed by Enter: Space stays the freeze on it (decision 244)
    assert.equal(spaceToggles(el('BUTTON', { role: 'switch' })), false);
    assert.equal(spaceToggles(el('BUTTON')), false);
    assert.equal(spaceToggles(el('INPUT', { type: 'range' })), false);
  });

  it('freezes with Space only on the scanner screen, away from text and checkboxes', () => {
    assert.equal(freezeKeyApplies(el('BUTTON'), 'simulator'), true);
    assert.equal(freezeKeyApplies(el('INPUT', { type: 'range' }), 'simulator'), true);
    assert.equal(freezeKeyApplies(null, 'simulator'), true);
    assert.equal(freezeKeyApplies(el('INPUT', { type: 'checkbox' }), 'simulator'), false);
    assert.equal(freezeKeyApplies(el('TEXTAREA'), 'simulator'), false);
    // the impression sheet of the report: its checkboxes, and the page that Space scrolls
    assert.equal(freezeKeyApplies(el('INPUT', { type: 'checkbox' }), 'report'), false);
    assert.equal(freezeKeyApplies(el('BODY'), 'report'), false);
    assert.equal(freezeKeyApplies(el('BUTTON'), 'references'), false);
  });

  it('leaves Ctrl and ⌘ combinations to the browser, except undo in review mode', () => {
    assert.equal(shortcutApplies(key('c', { meta: true }), 'simulator'), false, '⌘C copies');
    assert.equal(shortcutApplies(key('c', { ctrl: true }), 'simulator'), false, 'Ctrl+C copies');
    assert.equal(shortcutApplies(key('=', { meta: true }), 'simulator'), false, '⌘+ zooms');
    assert.equal(shortcutApplies(key('-', { ctrl: true }), 'simulator'), false, 'Ctrl− zooms out');
    assert.equal(shortcutApplies(key('p', { ctrl: true }), 'simulator'), false, 'Ctrl+P prints');
    assert.equal(shortcutApplies(key('z', { meta: true }), 'simulator'), true);
    assert.equal(shortcutApplies(key('Z', { ctrl: true }), 'simulator'), true);
    assert.equal(shortcutApplies(key('c'), 'simulator'), true);
    assert.equal(shortcutApplies(key('ArrowLeft', { alt: true }), 'simulator'), true, 'Alt+← rocks');
    assert.equal(shortcutApplies(key('e', { alt: true }), 'simulator'), false, 'Alt+E is the browser menu');
  });

  it('takes the characters a keyboard writes with AltGr or Option as those characters', () => {
    // Spanish keyboards: «[» is AltGr+` on Windows (Ctrl+Alt on the page) and Option+` on macOS
    assert.equal(shortcutApplies(key('[', { ctrl: true, alt: true }), 'simulator'), true);
    assert.equal(shortcutApplies(key(']', { ctrl: true, alt: true }), 'simulator'), true);
    assert.equal(shortcutApplies(key('[', { alt: true }), 'simulator'), true);
    // a letter with AltGr is still not the letter's shortcut, nor is Ctrl alone with a character
    assert.equal(shortcutApplies(key('e', { ctrl: true, alt: true }), 'simulator'), false);
    assert.equal(shortcutApplies(key('[', { ctrl: true }), 'simulator'), false);
    assert.equal(shortcutApplies(key('+', { ctrl: true }), 'simulator'), false, 'Ctrl++ zooms in');
  });

  it('acts off the scanner screen only for the shortcuts sheet and Esc', () => {
    for (const screen of ['report', 'references']) {
      assert.equal(shortcutApplies(key('ArrowDown'), screen), false, `${screen}: the page scrolls`);
      assert.equal(shortcutApplies(key('p'), screen), false, `${screen}: no modality change unseen`);
      assert.equal(shortcutApplies(key('?'), screen), true);
      assert.equal(shortcutApplies(key('Escape'), screen), true);
    }
  });

  it('still yields the keys a focused widget handles itself', () => {
    assert.equal(focusOwnsKey(el('DIV', { role: 'tab' }), 'ArrowRight'), true);
    assert.equal(focusOwnsKey(el('BUTTON'), 'Enter'), true);
    assert.equal(focusOwnsKey(el('BUTTON'), 'c'), false);
  });

  it('a clicked tab takes no focus and releases the one held before (a select, a keyboard-focused tab)', () => {
    let prevented = false;
    let blurred = 0;
    const body = { blur: () => { blurred += 100; } };
    const select = { blur: () => { blurred++; } };
    keepFocusOffTab({ preventDefault: () => { prevented = true; } }, { activeElement: select, body });
    assert.equal(prevented, true);
    assert.equal(blurred, 1, 'the focused select lets go');
    keepFocusOffTab({ preventDefault: () => {} }, { activeElement: body, body });
    assert.equal(blurred, 1, 'the body is left alone');
    keepFocusOffTab({ preventDefault: () => {} }, undefined);
  });

  it('lets Alt+arrows (rock and tilt) through a focused tab', () => {
    for (const role of ['tab', 'tablist'])
      for (const k of ['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown'])
        assert.equal(focusOwnsKey(el('BUTTON', { role }), k, true), false, `${role} yields Alt+${k}`);
    assert.equal(focusOwnsKey(el('BUTTON', { role: 'tab' }), 'ArrowLeft', false), true, 'plain arrows still cycle the tabs');
    assert.equal(focusOwnsKey(el('INPUT', { type: 'range' }), 'ArrowLeft', true), true, 'a slider keeps its arrows');
  });

  it('gives the letters and Esc back to the scanner after a slider is dragged; text fields keep every key', () => {
    const range = el('INPUT', { type: 'range' });
    for (const k of ['k', 'p', 'c', '[', '-', '.', 'Escape', 'Enter'])
      assert.equal(focusOwnsKey(range, k), false, `range yields ${k}`);
    for (const k of ['ArrowLeft', 'ArrowUp', 'Home', 'End', 'PageUp', 'PageDown'])
      assert.equal(focusOwnsKey(range, k), true, `range keeps ${k}`);
    assert.equal(focusOwnsKey(el('INPUT', { type: 'checkbox' }), 'c'), false);
    assert.equal(focusOwnsKey(el('INPUT', { type: 'button' }), 'Enter'), true);
    // text, the guided «Vista objetivo» select (typeahead) and editable elements own every key
    for (const t of [el('INPUT', { type: 'text' }), el('INPUT', { type: 'number' }), el('TEXTAREA'), el('SELECT'),
      el('DIV', { editable: true })])
      assert.equal(focusOwnsKey(t, 'k'), true);
  });

  it('lets a widget shown disabled (the rotation dial while frozen) leave the arrows to the shortcuts', () => {
    assert.equal(focusOwnsKey(el('svg', { role: 'slider' }), 'ArrowRight'), true);
    assert.equal(focusOwnsKey(el('svg', { role: 'slider', ariaDisabled: 'true' }), 'ArrowRight'), false);
  });

  it('on a frozen image ← → step the cine like «.» and «,» (Shift five), unless a caliper has points', () => {
    const arrow = (k: string, shift = false, alt = false) => ({ key: k, shiftKey: shift, altKey: alt });
    assert.equal(frozenArrowStep(arrow('ArrowRight'), 0), 1);
    assert.equal(frozenArrowStep(arrow('ArrowLeft'), 0), -1);
    assert.equal(frozenArrowStep(arrow('ArrowRight', true), 0), 5);
    assert.equal(frozenArrowStep(arrow('ArrowLeft', true), 0), -5);
    assert.equal(frozenArrowStep(arrow('ArrowUp'), 0), null);
    assert.equal(frozenArrowStep(arrow('ArrowDown', true), 0), null);
    assert.equal(frozenArrowStep(arrow('ArrowLeft', false, true), 0), null, 'Alt+← is rock, dead while frozen');
    assert.equal(frozenArrowStep(arrow('ArrowRight'), 1), null, 'the frame stays under a half-placed caliper');
    assert.equal(frozenArrowStep(arrow('.'), 0), null);
  });

  it('guards «.» and «,» cine frame stepping against destroying an in-progress multi-point trace', () => {
    assert.equal(frozenCineStepKey('.', true, 0), 1);
    assert.equal(frozenCineStepKey(',', true, 0), -1);
    assert.equal(frozenCineStepKey('.', false, 0), null, 'live image ignores cine dot keys');
    assert.equal(frozenCineStepKey(',', false, 0), null);
    assert.equal(frozenCineStepKey('.', true, 1), null, 'blocked while VTI/Simpson/caliper trace has pending points');
    assert.equal(frozenCineStepKey(',', true, 3), null);
    assert.equal(frozenCineStepKey('x', true, 0), null);
  });

  it('leaves probe and depth keys dead on a frozen image, gain alive only on modalities that repaint live, and modality keys alive', () => {
    const probeAndDepth = ['q', 'E', 'w', 'S', 'ArrowUp', 'ArrowLeft', '[', ']'];
    const gainKeys = ['-', '+', '='];
    // Without a modality (or when examClosed passes undefined), gain keys stay dead for safety/backwards-compat
    for (const k of [...probeAndDepth, ...gainKeys])
      assert.equal(frozenKeyDead(k), true, `${k} is dead while frozen without modality`);
    // Color and CMM do not repaint colour gain while frozen -> gain keys stay dead
    for (const mod of ['color', 'cmm'] as const) {
      for (const k of [...probeAndDepth, ...gainKeys])
        assert.equal(frozenKeyDead(k, mod), true, `${k} is dead while frozen on ${mod}`);
    }
    // 2D, M-mode, PW, CW, TDI repaint gain live while frozen -> gain keys stay alive, probe/depth stay dead
    for (const mod of ['2d', 'm-mode', 'pw', 'cw', 'tdi'] as const) {
      for (const k of probeAndDepth)
        assert.equal(frozenKeyDead(k, mod), true, `${k} stays dead while frozen on ${mod}`);
      for (const k of gainKeys)
        assert.equal(frozenKeyDead(k, mod), false, `${k} repaints live while frozen on ${mod}`);
    }
    for (const k of ['2', 'c', 'M', 'p', 'x', 't', 'k', '.', ',', 'o', 'Escape', '?'])
      assert.equal(frozenKeyDead(k, '2d'), false, `${k} still acts while frozen`);
    assert.ok(SHORTCUTS.some((s) => s.keys === '← → ↑ ↓' && /congelada: cuadro ← →/.test(s.action)));
  });

  it('O runs the Auto of the live image: 2D gain in 2D and M-mode, the Doppler scale in PW, CW and TDI', () => {
    assert.equal(autoKeyAction('2d', false), 'image');
    assert.equal(autoKeyAction('m-mode', false), 'image');
    for (const m of ['pw', 'cw', 'tdi'] as const) assert.equal(autoKeyAction(m, false), 'spectral');
    // colour has no Auto on the quick bar, and a frozen image (a finished exam too) is not re-optimised
    assert.equal(autoKeyAction('color', false), null);
    assert.equal(autoKeyAction('cmm', false), null);
    for (const m of ['2d', 'm-mode', 'pw', 'cw', 'tdi'] as const) assert.equal(autoKeyAction(m, true), null);
    assert.equal(shortcutApplies(key('o', { alt: true }), 'simulator'), false, 'Alt+O is a menu accelerator');
  });

  it('lists O and the active-mode gain in the shortcuts sheet', () => {
    assert.ok(SHORTCUTS.some((s) => s.keys === 'O' && /Auto/.test(s.action)));
    assert.ok(SHORTCUTS.some((s) => s.keys === '- / +' && s.action === 'Ganancia del modo activo −/+ 2 dB'));
  });

  it('lists for a learner only keys that act without the developer tools, the caliper keys among them', () => {
    const learner = visibleShortcuts(false);
    assert.ok(!learner.some((s) => s.keys === 'R'), 'R toggles review mode only with the developer tools on');
    assert.ok(learner.every((s) => !s.devOnly));
    assert.ok(learner.some((s) => s.keys === 'Enter' && /cerrar el trazado/.test(s.action)));
    assert.ok(learner.some((s) => s.keys === 'Supr / Retroceso' && /deshacer el último punto/.test(s.action)));
    assert.deepEqual(visibleShortcuts(true), SHORTCUTS);
    assert.equal(new Set(SHORTCUTS.map((s) => s.keys)).size, SHORTCUTS.length, 'keys are unique (React keys)');
  });

  it('Escape cancels an in-flight 1-click guided auto-measurement before manual tool cleanup', async () => {
    const original = useSimStore.getState();
    let release!: () => void;
    try {
      useSimStore.setState({
        mode: 'exam',
        examFinished: false,
        ui: { ...original.ui, screen: 'simulator' },
      });
      const pending = runGuidedAutoMeasure('rv-2d', undefined, {
        runAutoChamberVolume: () =>
          new Promise((resolve) => {
            release = () => resolve({ ok: false, chamber: 'rv', reason: 'no-frame', message: '' });
          }),
      } as never);
      assert.equal(isGuidedAutoMeasureRunning(), true);
      let clearedManual = false;
      const handled = handleEscapeShortcut({
        activeMeasurementId: 'lv-edd',
        activeTool: 'caliper',
        teachingPointerOn: false,
        teachingArrows: [],
        reviewLinkParentId: null,
        reviewSelectedId: null,
        setActiveMeasurement: () => {
          clearedManual = true;
        },
        setActiveTool: () => {
          clearedManual = true;
        },
        setTeachingPointer: () => {},
        clearTeachingArrows: () => {},
        armReviewLink: () => {},
        selectReviewMarker: () => {},
      });
      assert.equal(handled, true);
      assert.equal(isGuidedAutoMeasureRunning(), false);
      assert.equal(clearedManual, false, 'Escape prioritizes cancelling the running auto-measurement');
      release();
      await pending;
    } finally {
      cancelGuidedAutoMeasure();
      useSimStore.setState(original);
    }
  });
});
