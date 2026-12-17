import { useEffect, useLayoutEffect, useRef, useState } from 'react';

/**
 * The interface's one tooltip (decision 199). Any element with `data-tip` gets it: after 350 ms under the pointer
 * (120 ms on keyboard focus), below the element or above it near the bottom edge, clamped to the window. An optional
 * `data-tip-key` lists the keys as chips. While it shows, the element is described by it (`aria-describedby`). It
 * replaces the browser's `title` bubbles, which came late, unstyled and never on focus.
 */
const HOVER_MS = 350;
const FOCUS_MS = 120;
const GAP = 7;

interface Tip {
  text: string;
  keys: string[];
  x: number;
  y: number;
  above: boolean;
}

function tipFor(el: HTMLElement): Tip | null {
  const text = el.getAttribute('data-tip');
  if (!text) return null;
  const keys = (el.getAttribute('data-tip-key') ?? '').split(' ').filter(Boolean);
  const r = el.getBoundingClientRect();
  const above = r.bottom + 72 > window.innerHeight;
  return { text, keys, x: r.left + r.width / 2, y: above ? r.top - GAP : r.bottom + GAP, above };
}

const INTERACTIVE_SELECTOR = 'button, input, select, textarea, a[href], [role="slider"], [role="button"], [role="switch"]';
const DISABLED_SELECTOR = ':disabled, [aria-disabled="true"]';
const ENABLED_CONTROL_SELECTOR =
  'button:not(:disabled):not([aria-disabled="true"]), input:not(:disabled):not([aria-disabled="true"]), select:not(:disabled):not([aria-disabled="true"]), textarea:not(:disabled):not([aria-disabled="true"]), [role="slider"]:not([aria-disabled="true"]), [role="button"]:not([aria-disabled="true"]), [role="switch"]:not([aria-disabled="true"])';

export interface TipTargetLike {
  matches(selector: string): boolean;
  closest(selector: string): unknown;
  querySelector(selector: string): unknown;
}

/**
 * True when a tooltip target is disabled directly, lies inside a disabled ancestor (`fieldset:disabled` /
 * `aria-disabled="true"`), or is a wrapper container (e.g. `RotationDial`, `Slider`, `Toggle`) whose interactive
 * controls are all disabled.
 */
export function isDisabledTipTarget(el: TipTargetLike): boolean {
  if (el.closest(DISABLED_SELECTOR)) return true;
  if (!el.matches(INTERACTIVE_SELECTOR)) {
    return el.querySelector(DISABLED_SELECTOR) !== null && el.querySelector(ENABLED_CONTROL_SELECTOR) === null;
  }
  return false;
}

export function TooltipLayer() {
  const [tip, setTip] = useState<Tip | null>(null);
  const box = useRef<HTMLDivElement>(null);
  const target = useRef<HTMLElement | null>(null);
  const timer = useRef<number | null>(null);
  const keyTimer = useRef<number | null>(null);
  /** when the pointer last went down: the focus a click gives its button is not a reason to show the tip */
  const lastPointerDown = useRef(-Infinity);

  useEffect(() => {
    let targetObs: MutationObserver | null = null;
    const stopObserving = () => {
      targetObs?.disconnect();
      targetObs = null;
    };
    const clear = () => {
      if (timer.current !== null) {
        clearTimeout(timer.current);
        timer.current = null;
      }
      if (keyTimer.current !== null) {
        clearTimeout(keyTimer.current);
        keyTimer.current = null;
      }
    };
    const hide = () => {
      clear();
      stopObserving();
      target.current?.removeAttribute('aria-describedby');
      target.current = null;
      setTip(null);
    };
    const arm = (el: HTMLElement, delay: number) => {
      if (isDisabledTipTarget(el)) return;
      if (el === target.current) return;
      clear();
      stopObserving();
      target.current?.removeAttribute('aria-describedby');
      setTip(null);
      target.current = el;
      if (typeof MutationObserver !== 'undefined') {
        targetObs = new MutationObserver(() => {
          const cur = target.current;
          if (!cur || !cur.isConnected || isDisabledTipTarget(cur)) {
            hide();
            return;
          }
          const updated = tipFor(cur);
          if (!updated) {
            hide();
            return;
          }
          setTip((prev) => (prev ? { ...prev, text: updated.text, keys: updated.keys } : prev));
        });
        targetObs.observe(el, {
          attributes: true,
          subtree: !el.matches(INTERACTIVE_SELECTOR),
          attributeFilter: ['disabled', 'aria-disabled', 'data-tip', 'data-tip-key'],
        });
      }
      timer.current = window.setTimeout(() => {
        timer.current = null;
        if (!el.isConnected || isDisabledTipTarget(el)) {
          hide();
          return;
        }
        const t = tipFor(el);
        if (!t) {
          hide();
          return;
        }
        el.setAttribute('aria-describedby', 'app-tooltip');
        setTip(t);
      }, delay);
    };
    const holder = (e: Event): HTMLElement | null =>
      e.target instanceof Element ? e.target.closest<HTMLElement>('[data-tip]') : null;
    const onOver = (e: Event) => {
      const el = holder(e);
      // the pointer crossed into something else: a tip whose element was removed gets no pointerout, so this is
      // what closes it
      if (
        target.current &&
        el !== target.current &&
        !(e.target instanceof Node && target.current.contains(e.target))
      )
        hide();
      if (el) arm(el, HOVER_MS);
    };
    const onOut = (e: Event) => {
      const el = holder(e);
      if (!el || el !== target.current) return;
      const to = (e as MouseEvent).relatedTarget;
      if (to instanceof Node && el.contains(to)) return;
      hide();
    };
    const onFocusIn = (e: Event) => {
      if (performance.now() - lastPointerDown.current < 500) return;
      const el = holder(e);
      if (el) arm(el, FOCUS_MS);
    };
    const onDown = () => {
      lastPointerDown.current = performance.now();
      hide();
    };
    const onFocusOut = (e: Event) => {
      if (holder(e) === target.current) hide();
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') return hide();
      // a key can change what the element says (Space turns «Congelar» into «Reanudar»): read it again once React
      // has drawn it. Also on the release: on the scanner's screen the press of Space never gets here, the freeze key
      // takes it (decision 244)
      if (keyTimer.current !== null) clearTimeout(keyTimer.current);
      keyTimer.current = window.setTimeout(() => {
        keyTimer.current = null;
        const el = target.current;
        if (!el?.isConnected || isDisabledTipTarget(el)) return hide();
        const t = tipFor(el);
        if (!t) return hide();
        setTip((prev) => (prev ? { ...prev, text: t.text, keys: t.keys } : prev));
      }, 0);
    };
    document.addEventListener('pointerover', onOver);
    document.addEventListener('pointerout', onOut);
    document.addEventListener('focusin', onFocusIn);
    document.addEventListener('focusout', onFocusOut);
    document.addEventListener('pointerdown', onDown, true);
    document.addEventListener('keydown', onKey, true);
    document.addEventListener('keyup', onKey, true);
    window.addEventListener('scroll', hide, true);
    return () => {
      clear();
      stopObserving();
      target.current?.removeAttribute('aria-describedby');
      target.current = null;
      document.removeEventListener('pointerover', onOver);
      document.removeEventListener('pointerout', onOut);
      document.removeEventListener('focusin', onFocusIn);
      document.removeEventListener('focusout', onFocusOut);
      document.removeEventListener('pointerdown', onDown, true);
      document.removeEventListener('keydown', onKey, true);
      document.removeEventListener('keyup', onKey, true);
      window.removeEventListener('scroll', hide, true);
    };
  }, []);

  // once measured, keep the box inside the window — and for controls inside the right-hand
  // console, keep it inside the console column so it never covers the ultrasound display
  useLayoutEffect(() => {
    const el = box.current;
    if (!el || !tip) return;
    const w = el.offsetWidth;
    let minLeft = 8;
    let maxRight = window.innerWidth - 8;
    const consoleEl = target.current?.closest('.console');
    if (consoleEl) {
      const cr = consoleEl.getBoundingClientRect();
      if (cr.width >= w + 12) {
        minLeft = Math.max(8, cr.left + 6);
        maxRight = Math.min(window.innerWidth - 8, cr.right - 6);
      }
    }
    const left = Math.max(minLeft, Math.min(maxRight - w, tip.x - w / 2));
    el.style.left = `${left}px`;
  }, [tip]);

  if (!tip) return null;
  return (
    <div
      ref={box}
      id="app-tooltip"
      role="tooltip"
      className={`tooltip${tip.above ? ' above' : ''}`}
      style={{ left: tip.x, top: tip.y }}
    >
      {tip.text}
      {tip.keys.length > 0 && (
        <span className="tooltip-keys">
          {tip.keys.map((k, i) => (
            <kbd key={i} className="kbd">
              {k}
            </kbd>
          ))}
        </span>
      )}
    </div>
  );
}
