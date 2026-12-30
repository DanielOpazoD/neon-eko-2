import { useSyncExternalStore } from 'react';

type InstallPrompt = Event & { prompt(): Promise<unknown> };

/** One store per document. No browser access until startup, including during server rendering. */
export function createPwaStore(
  confirmUpdate = () => window.confirm('Al actualizar se perderá el estudio actual. ¿Actualizar ahora?'),
) {
  const listeners = new Set<() => void>();
  let prompt: InstallPrompt | null = null;
  let waiting: ServiceWorker | null = null;
  let requested: { worker: ServiceWorker; confirmed: boolean } | null = null;
  let reloadConfirmed = false;

  let state = {
    online: true,
    installed: false,
    canInstall: false,
    updateReady: false,
    async promptInstall() {
      const event = prompt;
      if (!event) return;
      prompt = null; // each browser prompt is single-use, including dismissals
      publish({ canInstall: false });
      try {
        await event.prompt();
      } catch {
        // The browser may revoke an install prompt before it is used.
      }
    },
    applyUpdate(studyAtRisk = false) {
      if (!waiting || requested || (studyAtRisk && !confirmUpdate())) return false;
      requested = { worker: waiting, confirmed: studyAtRisk };
      waiting.postMessage({ type: 'SKIP_WAITING' });
      publish({ updateReady: false });
      return true;
    },
  };

  function publish(change: Partial<typeof state>) {
    state = { ...state, ...change };
    for (const listener of listeners) listener();
  }

  async function start(win: Window, script: string | null) {
    const nav = win.navigator;
    publish({
      online: nav.onLine !== false,
      installed: win.matchMedia?.('(display-mode: standalone)').matches ||
        !!(nav as Navigator & { standalone?: boolean }).standalone,
    });
    win.addEventListener('online', () => publish({ online: true }));
    win.addEventListener('offline', () => publish({ online: false }));
    if (!script || !win.isSecureContext || !('serviceWorker' in nav)) return;

    const workers = nav.serviceWorker;
    win.addEventListener('beforeinstallprompt', (event) => {
      event.preventDefault();
      if (state.installed) return;
      prompt = event as InstallPrompt;
      // A browser can prompt before the offline cache has finished installing.
      if (workers.controller) publish({ canInstall: true });
    });
    win.addEventListener('appinstalled', () => {
      prompt = null;
      publish({ installed: true, canInstall: false });
    });

    const registration = await workers.register(script);
    if (!registration) return; // some browsers stub registration when workers are blocked
    const syncWorker = () => {
      waiting = workers.controller ? registration.waiting : null;
      if (requested?.worker.state === 'redundant') requested = null;
      const canInstall = !!workers.controller && !!prompt;
      const updateReady = !!waiting && !requested;
      if (state.updateReady !== updateReady || state.canInstall !== canInstall) {
        publish({ canInstall, updateReady });
      }
    };
    const watchInstallation = () => {
      registration.installing?.addEventListener('statechange', syncWorker);
      syncWorker();
    };
    registration.addEventListener('updatefound', watchInstallation);
    watchInstallation();
    workers.addEventListener('controllerchange', () => {
      // A first install or a different tab accepting an update must never reload this study.
      const ownUpdate = requested?.worker === workers.controller ? requested : null;
      requested = null;
      syncWorker();
      if (ownUpdate) {
        reloadConfirmed = ownUpdate.confirmed;
        win.location.reload();
      }
    });
  }

  return {
    start,
    getSnapshot: () => state,
    subscribe(listener: () => void) {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
    takeReloadConfirmation() {
      const confirmed = reloadConfirmed;
      reloadConfirmed = false;
      return confirmed;
    },
  };
}

export const pwa = createPwaStore();

export function usePwaState() {
  return useSyncExternalStore(pwa.subscribe, pwa.getSnapshot, pwa.getSnapshot);
}
