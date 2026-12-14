import { SimulatorCore } from '@/simulator/core/simulatorCore';
import {
  frameTransferList,
  trimTutorViewForWire,
  type MainToWorker,
  type SimInput,
  type WorkerToMain,
} from '@/simulator/core/protocol';
import { STRIP_TICK_HZ } from '@/simulator/core/mmodeStrip';
import { isStripModality } from '@/simulator/renderer/modality';
import type { ImagingModality } from '@/simulator/renderer/types';

/**
 * Web Worker entry. The worker drives its own clock (setTimeout at the simulated frame interval)
 * so the simulation keeps running independently of main-thread rAF throttling; the main thread
 * only sends inputs when they change and recycles buffers (which doubles as back-pressure ack).
 */
let core: SimulatorCore | null = null;
let input: SimInput | null = null;
let lastTick = 0;
let outstanding = 0;
let lastPostMs = 0;
let timer: ReturnType<typeof setTimeout> | null = null;
/** Absolute time (ms) the next tick is due, and how late the current one fired (diagnostics). */
let nextDue = 0;
let lateMs = 0;
let lastFps = 30;
/**
 * Consecutive ticks that threw. Each one is reported and retried after a pause; after MAX_TICK_FAILURES the
 * worker stops instead of retrying forever against a broken core (engineering audit, A5). A successful tick or
 * a new case resets the count.
 */
let tickFailures = 0;
export const MAX_TICK_FAILURES = 5;
export const TICK_RETRY_MS = 500;

/** Slowest rate a strip advances at (Hz), defined with the M-mode trace budget it sizes (mmodeStrip.ts). */
export { STRIP_TICK_HZ };

/**
 * Interval to the next tick (ms): the cadence the core forms frames at, within 12–50 ms, and at least STRIP_TICK_HZ with a
 * strip. In the spectral modes the 2D keeps a quarter of its frame rate (decision 212), and pacing at that cadence moved
 * the sweep and the ECG in 50 ms jumps. Frozen, 80 ms: such a tick sends a frame only if the one shown changed.
 */
export function tickIntervalMs(
  cadenceHz: number,
  modality: ImagingModality,
  frozen: boolean,
): number {
  if (frozen) return 80;
  const hz = isStripModality(modality) ? Math.max(cadenceHz, STRIP_TICK_HZ) : cadenceHz;
  return Math.max(12, Math.min(50, 1000 / hz));
}

const post = (m: WorkerToMain, transfer?: Transferable[]): void => {
  (self as unknown as Worker).postMessage(m, transfer ?? []);
};

function schedule(delayMs: number): void {
  if (timer) clearTimeout(timer);
  timer = setTimeout(tick, delayMs);
}

/** Wake once for the latest live probe state. Further input never postpones an already scheduled wake. */
function scheduleProbeFrame(): void {
  if (!core?.needsProbeFrame || outstanding >= 2 || tickFailures) return;
  const due = performance.now() + 1;
  if (timer !== null && nextDue > 0 && nextDue <= due) return;
  nextDue = due;
  schedule(1);
}

function tick(): void {
  timer = null;
  if (!core || !input) return;
  // nobody is looking (another screen, a hidden tab): no more ticks until an input wakes the scanner. The clock and
  // the schedule restart then, so simulated time does not jump over the pause
  if (input.paused) {
    lastTick = 0;
    nextDue = 0;
    return;
  }
  const tStart = performance.now();
  lateMs = nextDue > 0 ? Math.max(0, tStart - nextDue) : 0;
  const now = tStart / 1000;
  const dt = lastTick ? now - lastTick : 1 / 60;
  lastTick = now;
  try {
    const t0 = performance.now();
    // two frames still to draw: the main thread is behind, so the core simulates on without composing a frame to drop
    const out = core.step(dt, outstanding < 2);
    const stepMs = performance.now() - t0;
    tickFailures = 0;
    if (out) {
      out.stats = {
        ...out.stats,
        stepMs: Number(stepMs.toFixed(1)),
        postMs: Number(lastPostMs.toFixed(2)),
        lateMs: Number(lateMs.toFixed(1)),
        dropped: core.droppedFrames,
      };
      outstanding++;
      const tp = performance.now();
      const wire = trimTutorViewForWire(out);
      post({ type: 'frame', output: wire }, frameTransferList(wire));
      lastPostMs = performance.now() - tp;
    }
    // pace at the cadence the core forms frames at (at least STRIP_TICK_HZ with a strip) against an absolute schedule: a
    // timer that fires late shortens the next wait instead of lowering the frame rate (worker timers ran ~5 ms late under
    // load, 31.5 instead of 36.9 frames/s); after a stall longer than one interval the schedule restarts from now
    if (out) lastFps = out.cadenceHz;
    const targetMs = tickIntervalMs(lastFps, input.modality, input.frozen);
    nextDue = nextDue > 0 && tStart - nextDue < targetMs ? nextDue + targetMs : tStart + targetMs;
    schedule(Math.max(1, nextDue - performance.now()));
  } catch (e) {
    tickFailures++;
    // the learner reads the message; the stack goes to the console (decision 154)
    const detail = e instanceof Error ? e.message : String(e);
    console.error('sim.worker: fallo del paso de simulación', e);
    if (tickFailures >= MAX_TICK_FAILURES) {
      post({
        type: 'error',
        message: `Simulación detenida tras ${tickFailures} errores consecutivos; recarga el caso. (${detail})`,
      });
      return;
    }
    post({ type: 'error', message: detail });
    schedule(TICK_RETRY_MS);
  }
}

self.onmessage = async (ev: MessageEvent<MainToWorker>) => {
  const msg = ev.data;
  try {
    if (msg.type === 'init' || msg.type === 'loadCase') {
      // the previous case's core gives back its WebGL2 context before the new one takes one (decision 172)
      core?.dispose();
      core = new SimulatorCore(msg.caseDef, msg.input);
      input = msg.input;
      lastTick = 0;
      outstanding = 0;
      nextDue = 0;
      lastFps = 30;
      tickFailures = 0;
      post({
        type: 'ready',
        truth: core.truth,
        caseId: msg.caseDef.id,
        phaseMarks: core.phaseMarks(),
        lvLengthCm: core.lvLengthCm(),
        generation: msg.generation,
      });
      schedule(1);
      return;
    }
    if (!core) return;
    if (msg.type === 'recycle') {
      core.recycle(msg.buffer);
      outstanding = Math.max(0, outstanding - 1);
      scheduleProbeFrame();
      return;
    }
    if (msg.type === 'input') {
      // frozen, the worker ticks every 80 ms; a new cine frame (scrubbing on the ECG, the cine loop) is formed at once
      // instead, or the loop showed at most 12.5 frames/s of a cine acquired at 50–90 (decision 197)
      const newFrame =
        msg.input.frozen &&
        input?.frozen &&
        (msg.input.cineOffset !== input.cineOffset ||
          msg.input.color.palette !== input.color.palette ||
          msg.input.color.showVariance !== input.color.showVariance ||
          msg.input.color.baselineShiftMps !== input.color.baselineShiftMps ||
          (msg.input.spectral.reject ?? 0) !== (input.spectral.reject ?? 0) ||
          (msg.input.spectral.gainDb ?? 0) !== (input.spectral.gainDb ?? 0) ||
          msg.input.settings.tintMap !== input.settings.tintMap ||
          // the frozen 2D re-displayed at the console set now
          msg.input.settings.gainDb !== input.settings.gainDb ||
          msg.input.settings.dynamicRangeDb !== input.settings.dynamicRangeDb ||
          msg.input.settings.grayMap !== input.settings.grayMap ||
          msg.input.settings.tgcDb.join() !== input.settings.tgcDb.join());
      // the learner is back on the scanner: ticking resumes (a paused worker schedules nothing)
      const wake = input?.paused === true && !msg.input.paused;
      input = msg.input;
      const prevTruthVersion = core.truthVersion;
      core.setInput(msg.input);
      if (core.truthVersion !== prevTruthVersion) {
        post({ type: 'truth', truth: core.truth, caseId: core.caseDef.id });
      }
      if (newFrame || wake) {
        nextDue = 0;
        schedule(1);
      } else {
        scheduleProbeFrame();
      }
      return;
    }
    if (msg.type === 'request') {
      post({ type: 'response', id: msg.id, res: await core.requestForDisplay(msg.req) });
    }
  } catch (e) {
    // the message reaches the screen; the stack only the console (decision 154)
    console.error('sim worker:', e);
    post({ type: 'error', message: e instanceof Error ? e.message : String(e) });
  }
};
