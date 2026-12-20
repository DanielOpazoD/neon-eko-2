import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { useHudStore, useSimStore } from '@/app/store';
import { AcquireTab, showsIvcSniffToggle } from './console/AcquireTab';
import { MeasureTab } from './console/MeasureTab';
import { ModeBar } from './ModeBar';
import { TopBar, TopMenuContent } from './TopBar';

function staged<T extends object>(store: { getInitialState: () => T }, patch: Partial<T>, run: () => void): void {
  const initial = store.getInitialState();
  const saved: Partial<T> = {};
  for (const k of Object.keys(patch) as (keyof T)[]) saved[k] = initial[k];
  Object.assign(initial, patch);
  try {
    run();
  } finally {
    Object.assign(initial, saved);
  }
}

describe('R32 clean UI pruning (minimalist image/Doppler/measurements focus)', () => {
  it('AcquireTab removes permanent Patient respiration/position block and shows IVC sniff only on subcostal VCI (and skin-based in exam)', () => {
    // Non-exam: strictly subcostal-ivc on subcostal skin (never lingers after dragging to PLAX)
    assert.equal(showsIvcSniffToggle({ mode: 'sandbox', bestViewId: 'plax', targetViewId: 'plax', probeU: 2.5, probeV: 0.5 }), false);
    assert.equal(showsIvcSniffToggle({ mode: 'sandbox', bestViewId: 'plax', targetViewId: 'subcostal-ivc', probeU: 2.5, probeV: 0.5 }), false);
    assert.equal(showsIvcSniffToggle({ mode: 'sandbox', bestViewId: 'a4c', targetViewId: 'a4c', probeU: 9.5, probeV: -5.4 }), false);
    assert.equal(showsIvcSniffToggle({ mode: 'sandbox', bestViewId: 'subcostal-4c', targetViewId: 'subcostal-4c', probeU: 0, probeV: -9 }), false);
    assert.equal(showsIvcSniffToggle({ mode: 'sandbox', bestViewId: 'subcostal-ivc', targetViewId: null, probeU: 0, probeV: -9 }), true);
    assert.equal(showsIvcSniffToggle({ mode: 'sandbox', bestViewId: null, targetViewId: 'subcostal-ivc', probeU: 0, probeV: -9 }), true);

    // Safety valve: active inspiration always remains releasable on any window
    assert.equal(showsIvcSniffToggle({ mode: 'sandbox', bestViewId: 'plax', targetViewId: 'plax', probeU: 2.5, probeV: 0.5, respiration: 'inspiration' }), true);
    assert.equal(showsIvcSniffToggle({ mode: 'exam', bestViewId: null, targetViewId: null, probeU: 2.5, probeV: 0.5, respiration: 'inspiration' }), true);

    // Blind exam: never reads bestViewId, relies only on physical skin window
    assert.equal(showsIvcSniffToggle({ mode: 'exam', bestViewId: 'subcostal-ivc', targetViewId: 'subcostal-ivc', probeU: 2.5, probeV: 0.5 }), false);
    assert.equal(showsIvcSniffToggle({ mode: 'exam', bestViewId: null, targetViewId: null, probeU: 0, probeV: -9 }), true);

    const basePatient = useSimStore.getInitialState().patient;
    const baseProbe = useSimStore.getInitialState().probe;
    staged(useHudStore, { hud: null }, () => {
      staged(useSimStore, { mode: 'sandbox', targetViewId: 'a4c', probe: { ...baseProbe, u: 9.5, v: -5.4 }, patient: { ...basePatient, respiration: 'expiration' } }, () => {
        const html = renderToStaticMarkup(createElement(AcquireTab));
        assert.doesNotMatch(html, /aria-label="Respiración"/);
        assert.doesNotMatch(html, /aria-label="Posición del paciente"/);
        assert.doesNotMatch(html, /Inhalar \(VCI\)/);
        assert.match(html, /Historia clínica/);
        assert.match(html, /Ajuste manual de sonda/);
      });
      staged(useSimStore, { mode: 'sandbox', targetViewId: 'subcostal-ivc', probe: { ...baseProbe, u: 0, v: -9 }, patient: { ...basePatient, respiration: 'inspiration' } }, () => {
        const html = renderToStaticMarkup(createElement(AcquireTab));
        assert.match(html, /Inhalación activa \(soltar\)/);
        assert.match(html, /aria-pressed="true"/);
      });
    });

    // Store auto-posture & sniff cleanup when dragging onto/off subcostal or switching VCI -> SC 4C
    const s = useSimStore.getState();
    const origMode = s.mode;
    const origProbe = s.probe;
    const origPatient = s.patient;
    try {
      s.setMode('sandbox');
      s.setPatient({ position: 'left-lateral', respiration: 'expiration' });
      s.setProbe({ u: 2.5, v: 0.5 });
      // Dragging onto subcostal auto-adopts subcostal-supine (even in exam mode)
      s.setMode('exam');
      s.setProbe({ u: 0, v: -9 });
      assert.equal(useSimStore.getState().patient.position, 'subcostal-supine');
      s.setPatient({ respiration: 'inspiration' });
      // Dragging back off subcostal releases both subcostal-supine and sniff
      s.setProbe({ u: 2.5, v: 0.5 });
      assert.equal(useSimStore.getState().patient.position, 'left-lateral');
      assert.equal(useSimStore.getState().patient.respiration, 'expiration');
      // Switching preset VCI -> SC 4C ends the inspiratory sniff while staying subcostal-supine
      s.setMode('sandbox');
      s.setPatient({ position: 'subcostal-supine', respiration: 'inspiration' });
      s.startPresetView('subcostal-4c');
      assert.equal(useSimStore.getState().patient.position, 'subcostal-supine');
      assert.equal(useSimStore.getState().patient.respiration, 'expiration');
    } finally {
      s.setMode(origMode);
      s.setProbe(origProbe);
      s.setPatient(origPatient);
    }
  });

  it('TopBar exposes 1-click Informe & Sala oscura while keeping ModeSelect, Estudio, Motilidad VI & Modo clase inside ☰ menu', () => {
    const baseUi = useSimStore.getInitialState().ui;
    staged(useSimStore, { mode: 'sandbox', ui: { ...baseUi, screen: 'simulator', devMode: false } }, () => {
      const bar = renderToStaticMarkup(createElement(TopBar));
      assert.match(bar, /topbar-report-btn/, '1-click Informe button lives on TopBar');
      assert.match(bar, /topbar-room-btn/, '1-click Sala oscura toggle lives on TopBar');
      assert.doesNotMatch(bar, /aria-label="Modo del producto"/, 'ModeSelect stays inside ☰ menu');
      assert.doesNotMatch(bar, /topbar-mode-pill/, 'default Libre mode needs no extra mode badge');
      assert.match(bar, /aria-label="Menú"/);

      const menu = renderToStaticMarkup(
        createElement(TopMenuContent, { recording: false, setRecording: () => {}, close: () => {} }),
      );
      assert.doesNotMatch(menu, />Informe/, 'Informe is not duplicated inside ☰ menu');
      assert.doesNotMatch(menu, /Modo sala oscura/, 'Sala oscura is not duplicated inside ☰ menu');
      assert.match(menu, /Estudio y capturas/);
      assert.match(menu, /Motilidad VI/);
      assert.match(menu, /aria-label="Modo del producto"/);
      assert.match(menu, /Modo clase \(proyector\)/);
    });

    staged(useSimStore, { mode: 'exam', ui: { ...baseUi, screen: 'simulator', devMode: false } }, () => {
      const bar = renderToStaticMarkup(createElement(TopBar));
      assert.match(bar, /topbar-mode-pill[^>]*>Examen</, 'active Exam mode remains visibly signaled');
    });
  });

  it('MeasureTab eliminates double sub-tabs (.measure-subtabs) in default Medir view while keeping Estudio/Motilidad reachable with back link', () => {
    const baseUi = useSimStore.getInitialState().ui;
    staged(useSimStore, { mode: 'sandbox', modality: '2d', ui: { ...baseUi, measureSection: 'medir' } }, () => {
      const html = renderToStaticMarkup(createElement(MeasureTab));
      assert.doesNotMatch(html, /measure-subtabs/, 'double tab bar removed from default MeasureTab');
      assert.doesNotMatch(html, /Motilidad VI/);
      assert.match(html, /quick-measure-tools/);
      assert.match(html, /Protocolo completo \(manual\)/);
    });

    staged(useSimStore, { mode: 'sandbox', modality: '2d', ui: { ...baseUi, measureSection: 'capturas' } }, () => {
      const html = renderToStaticMarkup(createElement(MeasureTab));
      assert.doesNotMatch(html, /measure-subtabs/);
      assert.match(html, /← Volver a Medir/);
      assert.match(html, /<span id="study-tab" tabindex="-1" class="measure-subview-title">Estudio y capturas<\/span>/);
    });

    staged(useSimStore, { mode: 'sandbox', modality: '2d', ui: { ...baseUi, measureSection: 'motilidad' } }, () => {
      const html = renderToStaticMarkup(createElement(MeasureTab));
      assert.doesNotMatch(html, /measure-subtabs/);
      assert.match(html, /← Volver a Medir/);
      assert.match(html, /Motilidad VI/);
    });
  });

  it('ModeBar omits Señalar and Modo clase buttons both live and frozen while preserving modalities, freeze, store, and Torso 3D', () => {
    const baseUi = useSimStore.getInitialState().ui;
    for (const frozen of [false, true]) {
      staged(useSimStore, { mode: 'sandbox', modality: '2d', frozen, ui: { ...baseUi, showTorso: true } }, () => {
        const html = renderToStaticMarkup(createElement(ModeBar, { onShowStudy: () => {} }));
        assert.doesNotMatch(html, /Señalar/, `ModeBar (frozen=${frozen}) must omit Señalar`);
        assert.doesNotMatch(html, /Modo clase \(proyector\)/, `ModeBar (frozen=${frozen}) must omit Modo clase`);
        assert.match(html, /aria-label="Torso 3D"/);
        assert.match(html, frozen ? /Reanudar/ : /Congelar/);
        assert.match(html, /Guardar/);
        if (!frozen) assert.match(html, /quick-bar docked/, 'live ModeBar docks contextual acquisition controls');
        else assert.doesNotMatch(html, /quick-bar docked/, 'frozen ModeBar yields central slot to CineControls');
      });
    }
  });
});
