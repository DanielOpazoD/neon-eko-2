import assert from 'node:assert/strict';
import { getEventListeners } from 'node:events';
import { describe, it, type TestContext } from 'node:test';
import { useHudStore, useSimStore } from '@/app/store';
import type { SimOutput } from '@/simulator/core/protocol';
import { framePlaxOutflow } from '@/simulator/probe/pose';
import { bindCanvasProbe } from './bindCanvasProbe';
import {
  moveProbeDrag, probeTelemetry, probeWheel, startProbeDrag, type WheelBurst,
} from './canvasProbeControl';

const modalities = ['2d', 'color', 'pw', 'cw', 'tdi', 'm-mode', 'cmm'] as const;
const live = useSimStore.getInitialState();
const down = { clientX: 100, clientY: 80, button: 0 };
const point = (x: number, y = 0) => ({ clientX: 100 + x, clientY: 80 + y, shiftKey: false, altKey: false });
const notch = { timeStamp: 0, deltaX: 0, deltaY: 100, deltaMode: 0, shiftKey: false, ctrlKey: false, metaKey: false, altKey: false };

describe('Live sector input', () => {
  it('reserves primary drag for 2D and accepts secondary drag and wheel in every modality', () => {
    for (const modality of modalities) {
      const st = { ...live, modality };
      assert.equal(!!startProbeDrag(st, down, true), modality === '2d');
      assert.ok(startProbeDrag(st, { ...down, button: 2 }, true));
      assert.ok(probeWheel(st, notch, 0, null));
    }
    assert.equal(startProbeDrag(live, { ...down, button: 1 }, true), null);
    for (const button of [0, 2]) {
      const press = { ...down, button };
      assert.equal(startProbeDrag(live, press, false), null);
      assert.equal(startProbeDrag({ ...live, frozen: true }, press, true), null);
      for (const st of [
        { ...live, activeTool: 'vti' as const },
        { ...live, mode: 'exam' as const, examFinished: true },
        { ...live, ui: { ...live.ui, reviewMode: true } },
      ]) {
        assert.equal(startProbeDrag(st, press, true), null);
        assert.equal(probeWheel(st, notch, 0, null), null);
      }
    }
  });

  it('increments the held pose in CSS pixels, switching modifiers without a jump', () => {
    for (const button of [0, 2]) {
      const drag = startProbeDrag(live, { ...down, button }, true)!;
      const a = moveProbeDrag(drag, point(10, -20));
      assert.deepEqual(a.action, { kind: 'angle', delta: { tiltDeg: 4.4, rockDeg: 2.2 } });
      const b = moveProbeDrag(a.drag, { ...point(30, -10), shiftKey: true });
      assert.deepEqual(b.action, { kind: 'slide', delta: { u: 0.3, v: -0.15 } });
      const c = moveProbeDrag(b.drag, { ...point(20, 0), altKey: true });
      assert.deepEqual(c.action, { kind: 'rotate', delta: { rotationDeg: -3.5 } });
    }
  });

  it('consumes discrete notches, fractional trackpad motion and macOS horizontal Shift-wheel', () => {
    const rotate = (rotationDeg: number) => ({ kind: 'rotate', delta: { rotationDeg } });
    const first = probeWheel(live, notch, 0, null)!;
    assert.deepEqual(first.action, rotate(3));
    assert.deepEqual(probeWheel(live, { ...notch, deltaY: -10, timeStamp: 20 }, 0, first.burst)?.action, rotate(-0.75));
    for (const deltaY of [0, 0.0000001]) {
      const event = { ...notch, deltaY, deltaX: -40, shiftKey: true };
      assert.deepEqual(probeWheel(live, event, 0, null)?.action, rotate(-10));
    }
    assert.deepEqual(probeWheel(live, { ...notch, shiftKey: true, deltaX: -40 }, 0, null)?.action, rotate(10));
    assert.equal(probeWheel(live, { ...notch, deltaX: 30, deltaY: 0 }, 0, null), null);
  });

  it('accumulates pinch motion only inside one burst, independently of cine and rotation', () => {
    let previous: WheelBurst | null = null;
    function pinch(timeStamp: number, deltaY: number) {
      const { burst, action } = probeWheel(live, { ...notch, ctrlKey: true, timeStamp, deltaY }, 0, previous)!;
      previous = burst;
      return action;
    }
    assert.deepEqual(pinch(10, -80), { kind: 'depth', step: -1 });
    assert.equal(pinch(20, 10), null);
    assert.equal(pinch(30, 29), null);
    assert.deepEqual(pinch(40, 1), { kind: 'depth', step: 1 });
    assert.equal(pinch(50, 30), null);
    assert.deepEqual(pinch(400, -1), { kind: 'depth', step: -1 });
    assert.equal(pinch(420, 10), null);
    assert.deepEqual(probeWheel({ ...live, frozen: true }, notch, 0, previous)?.action, { kind: 'cine', step: 1 });
  });

  it('can only format raw dial values, including in a blind exam', () => {
    const probe = { tiltDeg: 6, rockDeg: -2, u: 0.4, v: -0.2, rotationDeg: 45, pressure: 0.75 };
    assert.deepEqual((['angle', 'slide', 'rotate', 'pressure', 'depth', 'cine'] as const)
      .map(kind => probeTelemetry(kind, probe, 18)), [
      'Tilt +6° · Rock −2°', 'Deslizar +0,4 · −0,2 cm', 'Rot 45°', 'Presión 75%', 'Prof. 18 cm', '',
    ]);
  });
});

// Exercise the actual store and native event binding without a browser or a running simulator.
function mount(t: TestContext) {
  const timers = new Map<number, () => void>();
  let seq = 0;
  const win = Object.assign(new EventTarget(), {
    setTimeout(fn: () => void, ms: number) { assert.equal(ms, 450); timers.set(++seq, fn); return seq; },
    clearTimeout(id: number) { timers.delete(id); },
  });
  const canvas = new EventTarget() as HTMLCanvasElement;
  const prev = globalThis.window;
  Object.assign(globalThis, { window: win });
  const state = { busy: false, pending: 0 };
  const binding = bindCanvasProbe(canvas, () => state.busy, () => state.pending, () => {});
  t.after(() => {
    binding.dispose();
    if (prev === undefined) Reflect.deleteProperty(globalThis, 'window');
    else Object.assign(globalThis, { window: prev });
    useSimStore.setState(live, true);
    useHudStore.setState(useHudStore.getInitialState(), true);
  });
  const mouse = (type: string, x: number, button = 0, buttons = 1) =>
    Object.assign(new Event(type, { cancelable: true }), point(x), { button, buttons }) as MouseEvent;
  const press = (segment: number | null = null, button = 0) => binding.press(mouse('mousedown', 0, button), true, segment);
  const wheel = (patch: Partial<WheelEvent> = {}) => {
    const { timeStamp, ...defaults } = notch;
    const e = Object.assign(new Event('wheel', { cancelable: true }), defaults, patch);
    canvas.dispatchEvent(e);
    return e.defaultPrevented;
  };
  return { win, canvas, binding, press, mouse, wheel, state, timers };
}

const get = useSimStore.getState;
describe('Canvas, gesture and store integration', () => {
  it('selects the pressed segment on release below 4 px only, including a final mouseup movement', t => {
    const { win, press, mouse } = mount(t);
    const before = get().probe;
    press(3);
    assert.equal(get().ui.selectedSegment, live.ui.selectedSegment);
    win.dispatchEvent(mouse('mouseup', 3.99));
    assert.equal(get().ui.selectedSegment, 3);
    assert.equal(get().probe, before);
    press(7);
    win.dispatchEvent(mouse('mouseup', 4));
    assert.equal(get().ui.selectedSegment, 3);
    assert.equal(get().probe.rockDeg, before.rockDeg + 4 * 0.22);
    press(9);
    win.dispatchEvent(mouse('mousemove', 3));
    win.dispatchEvent(mouse('mousemove', 2)); // path 4, displacement 2
    win.dispatchEvent(mouse('mouseup', 0));
    assert.equal(get().ui.selectedSegment, 3);
  });

  it('isolates right drag from ROI, AMM and gates, and consumes only its context menu', t => {
    const { win, canvas, press, mouse, binding, state } = mount(t);
    const context = () => canvas.dispatchEvent(mouse('contextmenu', 5, 2));
    assert.ok(context());
    state.busy = true;
    assert.equal(press(), false);
    state.busy = false;
    useSimStore.setState({ probe: framePlaxOutflow(get().probe), targetViewId: 'plax' });
    for (const modality of modalities) {
      useSimStore.setState({ modality });
      const st = get();
      assert.ok(press(null, 2));
      win.dispatchEvent(Object.assign(mouse('mousemove', 12, 2, 2), { altKey: true }));
      assert.notEqual(get().probe.rotationDeg, st.probe.rotationDeg);
      assert.equal(get().color, st.color);
      assert.equal(get().anatomicalMmode, st.anatomicalMmode);
      assert.equal(get().cursorThetaRad, st.cursorThetaRad);
      assert.equal(get().gateDepthCm, st.gateDepthCm);
      win.dispatchEvent(mouse('mouseup', 12, 2));
      assert.equal(context(), false);
      assert.equal(binding.pill, null);
    }
  });

  it('respects pressure and depth bounds and clears feedback after 450 ms idle', t => {
    const { wheel, binding, timers } = mount(t);
    get().setProbe({ pressure: 0.98 });
    assert.ok(wheel({ altKey: true }));
    assert.equal(get().probe.pressure, 1);
    get().setProbe({ pressure: 0.01 });
    wheel({ altKey: true, deltaY: -100 });
    assert.equal(get().probe.pressure, 0);
    wheel({ altKey: true });
    assert.equal(get().probe.pressure, 0.05);
    get().setSettings({ depthCm: 29 });
    wheel({ metaKey: true });
    wheel({ ctrlKey: true });
    assert.equal(get().settings.depthCm, 30);
    get().setSettings({ depthCm: 6 });
    wheel({ ctrlKey: true, deltaY: -100 });
    assert.equal(get().settings.depthCm, 6);
    assert.equal(binding.pill?.text, 'Prof. 6 cm');
    assert.equal(timers.size, 1);
    for (const expire of timers.values()) expire();
    assert.equal(binding.pill, null);
  });

  it('scrubs only reviewable frames, stops playback and protects pending points in closed exams', t => {
    const { wheel, state } = mount(t);
    useHudStore.getState().setHud({ cineLength: 96, cineFirst: -2 } as SimOutput);
    useSimStore.setState({ frozen: true, mode: 'exam', examFinished: true, cinePlaying: true });
    const { probe, settings } = get();
    state.pending = 1;
    assert.equal(wheel(), false);
    assert.equal(get().cineOffset, 0);
    state.pending = 0;
    assert.ok(wheel({ ctrlKey: true }));
    assert.equal(get().cineOffset, -1);
    assert.equal(get().cinePlaying, false);
    wheel(); wheel();
    assert.equal(get().cineOffset, -2);
    for (let i = 0; i < 3; i++) wheel({ altKey: true, deltaY: -100 });
    assert.equal(get().cineOffset, 0);
    assert.equal(get().probe, probe);
    assert.equal(get().settings, settings);
    useSimStore.setState({ ui: { ...get().ui, reviewMode: true } });
    assert.equal(wheel(), false);
  });

  it('cancels drag, pill and all native listeners on interruption or unmount', t => {
    const { win, canvas, mouse, press, binding, timers } = mount(t);
    for (const cancel of [
      () => win.dispatchEvent(new Event('blur')),
      () => win.dispatchEvent(new Event('pointercancel')),
      () => win.dispatchEvent(mouse('mousemove', 30, 0, 0)),
      () => get().toggleFreeze(),
      () => useSimStore.setState({ modality: 'color' }),
      () => useSimStore.setState({ caseId: 'next' }),
      () => useSimStore.setState({ sessionEpoch: live.sessionEpoch + 1 }),
      () => binding.dispose(),
    ]) {
      useSimStore.setState(live, true);
      assert.ok(press(5));
      win.dispatchEvent(mouse('mousemove', 5));
      assert.ok(binding.pill);
      cancel();
      assert.equal(binding.dragging, false);
      assert.equal(binding.pill, null);
      assert.equal(timers.size, 0);
      for (const name of ['mousemove', 'mouseup']) assert.equal(getEventListeners(win, name).length, 0);
    }
    for (const name of ['blur', 'pointercancel']) assert.equal(getEventListeners(win, name).length, 0);
    for (const name of ['wheel', 'contextmenu', 'mousedown']) assert.equal(getEventListeners(canvas, name).length, 0);
  });
});
