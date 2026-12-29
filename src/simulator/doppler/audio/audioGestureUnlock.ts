/**
 * Tiny zero-dependency Web Audio gesture-unlock registry shared between lightweight UI buttons
 * (`ImageQuickBar`, `DopplerTab`), `App.tsx`, and the lazily loaded `DopplerAudio` module.
 *
 * Tracks two distinct global slots so toggling Audio ON -> OFF -> ON:
 *  1. Synchronously calls `.resume()` on the ALREADY-ACTIVE `AudioContext` inside the user click
 *     gesture (preserving Safari/iOS autoplay unlock across every toggle), and
 *  2. Never leaks an orphaned second `AudioContext`.
 */

const ACTIVE_AUDIO_CTX_KEY = '__echotwinActiveAudioCtx';
const SHARED_AUDIO_CTX_KEY = '__echotwinSharedAudioCtx';

type AudioContextCtor = typeof AudioContext;

function getAudioContextCtor(): AudioContextCtor | null {
  const g = globalThis as unknown as {
    AudioContext?: AudioContextCtor;
    webkitAudioContext?: AudioContextCtor;
  };
  return g.AudioContext ?? g.webkitAudioContext ?? null;
}

function resumeIfOpen(ctx: AudioContext): void {
  if (ctx.state !== 'closed') {
    void ctx.resume?.().catch(() => {});
  }
}

/**
 * Synchronously unlocks or resumes Doppler audio inside a user click/toggle gesture without
 * statically importing `dopplerAudio.ts` or `dopplerWorklet.ts`.
 */
export function unlockSharedAudioContext(): AudioContext | null {
  const Ctor = getAudioContextCtor();
  if (!Ctor) return null;
  const g = globalThis as Record<string, unknown>;

  // 1. If a live DopplerAudio instance already owns a non-closed AudioContext, resume IT
  //    synchronously inside the user gesture instead of allocating a second orphaned context.
  const active = g[ACTIVE_AUDIO_CTX_KEY] as AudioContext | undefined;
  if (active && active.state !== 'closed' && active instanceof Ctor) {
    resumeIfOpen(active);
    return active;
  }

  // 2. Otherwise reuse or pre-create the pending shared AudioContext for DopplerAudio.start().
  let pending = g[SHARED_AUDIO_CTX_KEY] as AudioContext | undefined;
  if (!pending || pending.state === 'closed' || !(pending instanceof Ctor)) {
    try {
      pending = new Ctor();
    } catch {
      return null;
    }
    g[SHARED_AUDIO_CTX_KEY] = pending;
  }
  resumeIfOpen(pending);
  return pending;
}

/** Adopt a pending gesture-unlocked AudioContext if present, clearing the pending slot. */
export function adoptSharedAudioContext(Ctor: AudioContextCtor): AudioContext | null {
  const g = globalThis as Record<string, unknown>;
  const shared = g[SHARED_AUDIO_CTX_KEY] as AudioContext | undefined;
  if (shared && shared.state !== 'closed' && shared instanceof Ctor) {
    delete g[SHARED_AUDIO_CTX_KEY];
    return shared;
  }
  if (shared && shared.state === 'closed') {
    delete g[SHARED_AUDIO_CTX_KEY];
  }
  return null;
}

/** Register the live AudioContext owned by an active `DopplerAudio` instance. */
export function registerActiveAudioContext(ctx: AudioContext): void {
  const g = globalThis as Record<string, unknown>;
  g[ACTIVE_AUDIO_CTX_KEY] = ctx;
}

/** Clear the active AudioContext registration when `DopplerAudio.stop()` tears down `ctx`. */
export function unregisterActiveAudioContext(ctx: AudioContext | null): void {
  if (!ctx) return;
  const g = globalThis as Record<string, unknown>;
  if (g[ACTIVE_AUDIO_CTX_KEY] === ctx) {
    delete g[ACTIVE_AUDIO_CTX_KEY];
  }
}

/**
 * Suspend any unadopted pending AudioContext if audio was toggled OFF before the lazy
 * `dopplerAudio` chunk finished loading, preventing an idle running context from leaking.
 */
export function suspendPendingAudioContext(): void {
  const g = globalThis as Record<string, unknown>;
  const pending = g[SHARED_AUDIO_CTX_KEY] as AudioContext | undefined;
  if (!pending) return;
  if (pending.state === 'closed') {
    delete g[SHARED_AUDIO_CTX_KEY];
    return;
  }
  if (pending.state === 'running' && typeof pending.suspend === 'function') {
    void pending.suspend().catch(() => {});
  }
}
