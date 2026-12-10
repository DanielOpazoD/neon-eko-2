import React from 'react';
import { createRoot } from 'react-dom/client';
import { App } from '@/app/App';
import { useHudStore, useSimStore } from '@/app/store';
import '@/app/fonts.css';
import '@/app/styles.css';

async function start() {
  if (parent === window) throw new Error();
  const response = await fetch('./lectura.json', { cache: 'no-store' });
  if (!response.ok) throw new Error();
  const study = await response.json() as { reader: string; cases: { code: string; model: string }[] };
  const index = study.cases.findIndex((item) => item.code === location.hash.slice(1));
  const item = study.cases[index];
  if (!item) throw new Error();
  document.title = study.reader + ' · Exploración ' + (index + 1);

  const store = useSimStore.getState();
  store.setMode('exam', item.model);
  const lockedUi = { screen: 'simulator' as const, tutorialDone: true, devMode: false,
    showHints: false, devPanel: false, showPhysics: false, reviewMode: false };
  store.setUi({ ...lockedUi, showTorso: true, minimal: false, roomMode: false, consoleTab: 'adquirir' });
  useSimStore.setState({
    setUi: (patch) => store.setUi({ ...patch, ...lockedUi }),
    setMode: () => {}, loadCase: () => {}, finishExam: () => {},
  });
  let pausedBySheet = false;
  window.addEventListener('message', (event) => {
    if (event.origin !== location.origin || event.source !== parent) return;
    const state = useSimStore.getState();
    if (event.data === 'eko-pausa' && !state.frozen) {
      state.toggleFreeze();
      pausedBySheet = true;
    } else if (event.data === 'eko-reanuda' && pausedBySheet) {
      if (state.frozen) state.toggleFreeze();
      pausedBySheet = false;
    }
  });
  const unsubscribe = useHudStore.subscribe((state) => {
    if (state.hud) {
      parent.postMessage({ type: 'eko-imagen', code: item.code }, location.origin);
      unsubscribe();
    }
  });
  createRoot(document.getElementById('root')!).render(<React.StrictMode><App /></React.StrictMode>);
}

start().catch(() => {
  const root = document.getElementById('root')!;
  root.textContent = 'Abre la exploración desde la hoja de tu lector. ';
  const link = document.createElement('a');
  link.href = './index.html';
  link.target = '_top';
  link.textContent = 'Ir a la hoja';
  root.append(link);
});
