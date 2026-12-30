import { useSimStore } from '@/app/store';
import {
  moveProbeDrag,
  probeContextChanged,
  probeTelemetry,
  probeWheel,
  PROBE_PILL_MS,
  startProbeDrag,
  type ProbeAction,
  type ProbeDrag,
  type ProbePill,
  type WheelBurst,
} from './canvasProbeControl';

/** Keep native non-passive wheel and edge-crossing mouse drags local to one mounted display. */
export function bindCanvasProbe(
  canvas: HTMLCanvasElement,
  busy: () => boolean,
  pendingPoints: () => number,
  redraw: () => void,
) {
  const lifetime = new AbortController();
  const { signal } = lifetime;
  let mouse: AbortController | null = null;
  let drag: ProbeDrag | null = null;
  let wheel: WheelBurst | null = null;
  let pill: ProbePill | null = null;
  let expiry: number | undefined;
  let consumedRight = false;

  function clearPill() {
    window.clearTimeout(expiry);
    if (!pill) return;
    pill = null;
    if (!signal.aborted) redraw();
  }

  function cancel() {
    mouse?.abort();
    mouse = null;
    drag = null;
    wheel = null;
    consumedRight = false;
    clearPill();
  }

  function apply(action: ProbeAction | null) {
    if (!action) return;
    const st = useSimStore.getState();
    // Store setters own all bounds. setCineOffset also pauses playback at either end.
    if (action.kind === 'cine') return st.setCineOffset(st.cineOffset - action.step);
    if ('delta' in action) st.nudgeProbe(action.delta, { keepColorBox: true });
    else st.setSettings({ depthCm: st.settings.depthCm + action.step });
    const { probe, settings } = useSimStore.getState();
    const text = probeTelemetry(action.kind, probe, settings.depthCm);
    const changed = text !== pill?.text;
    pill = { text, expires: performance.now() + PROBE_PILL_MS };
    window.clearTimeout(expiry);
    expiry = window.setTimeout(clearPill, PROBE_PILL_MS);
    // Avoid a second overlay pass for every sub-degree trackpad tick.
    if (changed) redraw();
  }

  function move(e: MouseEvent) {
    if (!drag) return;
    if (e.type === 'mousemove' && !(e.buttons & (drag.button === 2 ? 2 : 1))) return cancel();
    const next = moveProbeDrag(drag, e);
    drag = next.drag;
    apply(next.action);
  }

  function release(e: MouseEvent) {
    if (!drag || e.button !== drag.button) return;
    move(e); // the release may be the first event across the click threshold
    const segment = drag.segment;
    const right = drag.button === 2;
    cancel();
    consumedRight = right; // some platforms dispatch contextmenu after mouseup
    if (segment) useSimStore.getState().setUi({ selectedSegment: segment });
  }

  canvas.addEventListener('mousedown', () => { consumedRight = false; }, { signal });
  canvas.addEventListener('contextmenu', (e) => {
    if (drag?.button === 2 || (consumedRight && e.button === 2)) e.preventDefault();
    consumedRight = false;
  }, { signal });
  canvas.addEventListener('wheel', (e) => {
    if (busy()) return;
    const next = probeWheel(useSimStore.getState(), e, pendingPoints(), wheel);
    if (!next) return;
    e.preventDefault();
    wheel = next.burst;
    apply(next.action);
  }, { passive: false, signal });
  window.addEventListener('blur', cancel, { signal });
  window.addEventListener('pointercancel', cancel, { signal });
  const unsubscribe = useSimStore.subscribe((next, prev) => {
    if (probeContextChanged(next, prev)) cancel();
  });

  return {
    get dragging() { return drag !== null; },
    get pill() { return pill; },
    press(e: MouseEvent, inSector: boolean, segment: number | null) {
      if (drag || busy()) return false;
      drag = startProbeDrag(useSimStore.getState(), e, inSector, segment);
      if (!drag) return false;
      e.preventDefault();
      mouse = new AbortController();
      window.addEventListener('mousemove', move, { signal: mouse.signal });
      window.addEventListener('mouseup', release, { signal: mouse.signal });
      return true;
    },
    dispose() {
      lifetime.abort();
      unsubscribe();
      cancel();
    },
  };
}
