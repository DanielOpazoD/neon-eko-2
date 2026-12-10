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

export function TooltipLayer() {
  const [tip, setTip] = useState<Tip | null>(null);
  const box = useRef<HTMLDivElement>(null);
  const target = useRef<HTMLElement | null>(null);
  const timer = useRef<number | null>(null);
  /** when the pointer last went down: the focus a click gives its button is not a reason to show the tip */
  const lastPointerDown = useRef(-Infinity);

  useEffect(() => {
    const clear = () => {
      if (timer.current !== null) {
        clearTimeout(timer.current);
        timer.current = null;
      }
    };
    const hide = () => {
      clear();
      target.current?.removeAttribute('aria-describedby');
      target.current = null;
      setTip(null);
    };
    const arm = (el: HTMLElement, delay: number) => {
      if (el === target.current) return;
      clear();
      target.current?.removeAttribute('aria-describedby');
      target.current = el;
      timer.current = window.setTimeout(() => {
        timer.current = null;
        if (!el.isConnected) {
          target.current = null;
          return;
        }
        const t = tipFor(el);
        if (!t) return;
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
      window.setTimeout(() => {
        const el = target.current;
        if (!el?.isConnected) return;
        const t = tipFor(el);
        if (t) setTip((prev) => (prev ? { ...prev, text: t.text, keys: t.keys } : prev));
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
