import { useEffect, useLayoutEffect, useRef, useState, type KeyboardEvent } from 'react';

export function useQuickPicker() {
  const [open, setOpen] = useState(false);
  const wrap = useRef<HTMLDivElement>(null);
  const trigger = useRef<HTMLButtonElement>(null);
  const start = useRef<'current' | 'first' | 'last'>('current');
  const items = () => Array.from(
    wrap.current?.querySelectorAll<HTMLButtonElement>('button[role^="menuitem"]:not(:disabled)') ?? [],
  );
  const close = () => {
    trigger.current?.focus();
    setOpen(false);
  };

  useLayoutEffect(() => {
    if (!open) return;
    const choices = items();
    const chosen = choices.find((item) => item.matches('[aria-current="true"], [aria-checked="true"]'));
    (start.current === 'last' ? choices.at(-1) :
      start.current === 'first' ? choices[0] : chosen ?? choices[0])?.focus();
  }, [open]);

  useEffect(() => {
    if (!open) return;
    const outside = (event: PointerEvent) => {
      if (!wrap.current?.contains(event.target as Node)) setOpen(false);
    };
    window.addEventListener('pointerdown', outside);
    return () => window.removeEventListener('pointerdown', outside);
  }, [open]);

  const onKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    if (!open && event.target === trigger.current && ['ArrowDown', 'ArrowUp'].includes(event.key)) {
      event.preventDefault();
      event.stopPropagation();
      start.current = event.key === 'ArrowDown' ? 'first' : 'last';
      setOpen(true);
      return;
    }
    if (!open) return;
    if (event.key === 'Escape' || event.key === 'Tab') {
      if (event.key === 'Escape') {
        event.preventDefault();
        event.stopPropagation();
      }
      close();
      return;
    }
    const choices = items();
    if (!choices.length) return;
    const index = choices.findIndex((item) => item === event.target);
    const next = event.key === 'Home' ? 0 : event.key === 'End' ? choices.length - 1 :
      event.key === 'ArrowUp' || event.key === 'ArrowLeft' ? (index - 1 + choices.length) % choices.length :
      event.key === 'ArrowDown' || event.key === 'ArrowRight' ? (index + 1) % choices.length : -1;
    if (next < 0) return;
    event.preventDefault();
    event.stopPropagation();
    choices[next]?.focus();
  };

  return {
    open, wrap, trigger, close, onKeyDown,
    toggle: () => {
      start.current = 'current';
      setOpen(!open);
    },
  };
}
