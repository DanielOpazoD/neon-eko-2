import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { useSimStore } from '@/app/store';
import type { AcquisitionOutput } from '@/simulator/core/acousticOutputModes';
import type { Measurement } from '@/simulator/measurements/types';
import { AcousticOutputView, type AcousticOutputViewProps } from './AcousticOutputCard';
import { MeasureTab, OneClickAutoHub } from './MeasureTab';

type Sim = ReturnType<typeof useSimStore.getInitialState>;

function staged<T extends object>(
  store: { getInitialState: () => T },
  patch: Partial<T>,
  run: () => void,
): void {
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

function aoOutput(over: Partial<AcquisitionOutput> = {}): AcquisitionOutput {
  return {
    mi: 1.4,
    tis: 0.9,
    tib: 0.9,
    isptaMWcm2: 95,
    stationary: false,
    limited: false,
    limitedBy: [],
    parts: [],
    ...over,
  };
}

function aoProps(over: Partial<AcousticOutputViewProps> = {}): AcousticOutputViewProps {
  return {
    out: aoOutput(),
    frozen: false,
    spectralMode: false,
    power2dDb: 0,
    powerDopplerDb: 0,
    onPower2d: () => {},
    onPowerDoppler: () => {},
    tip: (t) => t,
    ...over,
  };
}

function row(
  id: string,
  measurementId: string,
  label: string,
  extra: Partial<Measurement> = {},
): Measurement {
  return {
    id,
    kind: 'linear',
    measurementId,
    label,
    value: 4.8,
    units: 'cm',
    modality: '2d',
    sourceViewId: 'plax',
    viewScore: 92,
    frameId: 12,
    phase: 0,
    timeS: 1.2,
    geometry: [],
    imageQualityScore: 88,
    userAssisted: true,
    referenceGuidelineIds: [],
    createdAt: '2026-01-01T00:00:00Z',
    ...extra,
  };
}

function renderHub(over: Partial<Parameters<typeof OneClickAutoHub>[0]> = {}): string {
  return renderToStaticMarkup(
    createElement(OneClickAutoHub, {
      measurements: [],
      modality: '2d',
      currentViewId: 'plax',
      displayedFrameId: null,
      cineWindow: null,
      showViewFeedback: true,
      showIdentity: true,
      measureAtSample: false,
      truth: null,
      closed: false,
      runningActionId: null,
      onRun: () => {},
      onInspect: () => {},
      ...over,
    }),
  );
}

function openGroups(html: string): string[] {
  return [...html.matchAll(/<details class="auto-group" data-auto-group="([^"]+)"([^>]*)>/g)]
    .filter((m) => /\bopen(?:="")?/.test(m[2] ?? ''))
    .map((m) => m[1]!);
}

describe('R29 G4 — Collapsible Salida acústica · ALARA card', () => {
  it('renders collapsed at default 0 dB with compact MI · TIS summary and preserves data-tour', () => {
    const html = renderToStaticMarkup(createElement(AcousticOutputView, aoProps()));
    assert.match(html, /<div class="section ao-inline-section" data-tour="acoustic-output">/);
    assert.match(html, /<details class="adv ao-details">/);
    assert.doesNotMatch(html, /<details class="adv ao-details" open/);
    assert.match(
      html,
      /<summary class="ao-summary"[^>]*><span>Salida · ALARA<\/span><span class="ao-summary-meta">MI 1\.4 · TIS 0\.9<\/span><\/summary>/,
    );
    assert.doesNotMatch(html, /class="[^"]*\bsmall\b/);
  });

  it('auto-opens when 2D or Doppler power is reduced, or when an ALARA warning/limit note is active', () => {
    const low2d = renderToStaticMarkup(createElement(AcousticOutputView, aoProps({ power2dDb: -3 })));
    assert.match(low2d, /<details class="adv ao-details" open="">/);

    const lowDoppler = renderToStaticMarkup(
      createElement(AcousticOutputView, aoProps({ spectralMode: true, powerDopplerDb: -6 })),
    );
    assert.match(lowDoppler, /<details class="adv ao-details" open="">/);

    // In 2D / non-spectral mode, a previously lowered Doppler power does NOT force ALARA open
    const staleDopplerIn2d = renderToStaticMarkup(
      createElement(AcousticOutputView, aoProps({ spectralMode: false, powerDopplerDb: -6 })),
    );
    assert.match(staleDopplerIn2d, /<details class="adv ao-details">/);
    assert.doesNotMatch(staleDopplerIn2d, /<details class="adv ao-details" open/);

    const warmTis = renderToStaticMarkup(
      createElement(AcousticOutputView, aoProps({ out: aoOutput({ tis: 2.3 }) })),
    );
    assert.match(warmTis, /<details class="adv ao-details" open="">/);

    const limited = renderToStaticMarkup(
      createElement(
        AcousticOutputView,
        aoProps({ out: aoOutput({ limited: true, limitedBy: ['mi'] }) }),
      ),
    );
    assert.match(limited, /<details class="adv ao-details" open="">/);

    // Exam mode drops data-tip from summary while staying collapsed at default 0 dB
    const examHtml = renderToStaticMarkup(
      createElement(AcousticOutputView, aoProps({ tip: () => undefined })),
    );
    assert.doesNotMatch(examHtml, /data-tip=/);
    assert.match(examHtml, /<details class="adv ao-details">/);
  });
});

describe('R29 G4 — Minimalist Medir hub (no quick-study-strip, universal view chips, smart collapsible groups)', () => {
  it('omits quick-study-strip and renders En PLAX contextual chip with done state once measured', () => {
    const empty = renderHub({ currentViewId: 'plax' });
    assert.doesNotMatch(empty, /quick-study-strip|Estudio básico/);
    assert.match(empty, /data-testid="view-suggested-measures"/);
    assert.match(empty, /<span class="auto-view-suggest-label">En PLAX<\/span>/);
    assert.match(empty, /class="ghost auto-view-chip"[^>]*><span>PLAX completo<\/span><span class="mod-chip">2D<\/span>/);

    const measured = renderHub({
      currentViewId: 'plax',
      measurements: [row('m1', 'lv-edd', 'DTDVI', { value: 4.8 })],
    });
    assert.match(
      measured,
      /class="ghost auto-view-chip done"[^>]*><span>PLAX completo<\/span><span class="auto-tile-val">✓ DTD 4\.8<\/span>/,
    );

    // A3C also surfaces contextual outflow/valve chips via acceptedViews
    const a3c = renderHub({ currentViewId: 'a3c' });
    assert.match(a3c, /<span class="auto-view-suggest-label">En A3C<\/span>/);

    // Off-target / invalid LVOT PW shows amber .review on En A5C chip (never green .done or ✓)
    const badLvot = renderHub({
      currentViewId: 'a5c',
      modality: 'pw',
      measurements: [
        row('pw1', 'lvot-vti', 'VTI TSVI', {
          kind: 'vti',
          modality: 'pw',
          value: 18.4,
          units: 'cm',
          sourceViewId: 'a5c',
          technique: {
            score: 0.25,
            findings: [{ code: 'placement', level: 'invalid', message: 'Muestra fuera del TSVI.' }],
          },
        }),
      ],
    });
    assert.match(
      badLvot,
      /class="ghost auto-view-chip review"[^>]*><span>VTI TSVI<\/span><span class="auto-tile-val">18\.4 cm<\/span>/,
    );
    assert.doesNotMatch(badLvot, /auto-view-chip done[^>]*><span>VTI TSVI<\/span>/);
  });

  it('keeps catalog groups collapsed while fresh En [Vista] covers the screen, and auto-opens once measured, running, prompted, or searched', () => {
    // Fresh views with En [Vista] keep catalog groups collapsed to avoid duplicate buttons
    assert.deepEqual(openGroups(renderHub({ currentViewId: 'plax' })), []);
    assert.deepEqual(openGroups(renderHub({ currentViewId: 'a4c', modality: '2d' })), []);
    assert.deepEqual(openGroups(renderHub({ currentViewId: 'a4c', modality: 'pw' })), []);
    assert.deepEqual(openGroups(renderHub({ currentViewId: 'a2c', modality: '2d' })), []);
    assert.deepEqual(openGroups(renderHub({ currentViewId: 'a5c' })), []);
    assert.deepEqual(openGroups(renderHub({ currentViewId: 'rv-focused' })), []);
    assert.deepEqual(openGroups(renderHub({ currentViewId: null })), []);
    assert.deepEqual(openGroups(renderHub({ currentViewId: 'psax-pm' })), []);

    // Once measured on the active view, the pertinent group opens to show derived KPIs & frame jumps
    assert.deepEqual(
      openGroups(renderHub({ currentViewId: 'plax', measurements: [row('m1', 'lv-edd', 'DTDVI', { value: 4.8 })] })),
      ['plax'],
    );
    assert.deepEqual(
      openGroups(
        renderHub({
          currentViewId: 'a4c',
          modality: 'pw',
          measurements: [row('e1', 'mitral-e', 'E mitral', { kind: 'velocity', modality: 'pw', value: 0.9, units: 'm/s', sourceViewId: 'a4c' })],
        }),
      ),
      ['diastole'],
    );

    // Active running action opens its group directly
    assert.deepEqual(openGroups(renderHub({ currentViewId: 'plax', runningActionId: 'tr-vmax' })), [
      'rv',
    ]);

    // «Medir en esta muestra» keeps the TSVI/aorta group open
    assert.deepEqual(openGroups(renderHub({ currentViewId: 'plax', measureAtSample: true })), [
      'lvot',
    ]);

    // Search filtering expands only matching group(s) and hides view suggestions
    const filtered = renderHub({ currentViewId: 'plax', initialQuery: 'FAC' });
    assert.match(filtered, /data-filtered="true"/);
    assert.deepEqual(openGroups(filtered), ['rv']);
    assert.doesNotMatch(filtered, /view-suggested-measures/);
  });

  it('keeps live KPI summaries inside <summary class="auto-group-head"> even when a group is collapsed', () => {
    const html = renderHub({
      currentViewId: 'plax',
      measurements: [
        row('e', 'mitral-e', 'E mitral', { kind: 'velocity', modality: 'pw', value: 1.0, units: 'm/s', sourceViewId: 'a4c' }),
        row('es', 'e-prime-septal', 'e′ septal', { kind: 'velocity', modality: 'tdi', value: 10, units: 'cm/s', sourceViewId: 'a4c' }),
      ],
    });
    // diastole is collapsed on PLAX, yet its <summary> header displays E/e′ KPI (and fresh PLAX stays collapsed too)
    assert.deepEqual(openGroups(html), []);
    assert.match(
      html,
      /<details class="auto-group" data-auto-group="diastole"><summary class="auto-group-head"><span class="auto-group-title">Llenado mitral y diástole del VI<\/span><span class="auto-group-kpi">E\/e′ 10\.0<\/span><\/summary>/,
    );
  });

  it('flattens practice MeasureTab without redundant Automedición chrome and keeps exam mode 100% untouched', () => {
    const baseUi = useSimStore.getInitialState().ui;
    const practicePatch: Partial<Sim> = {
      mode: 'sandbox',
      examFinished: false,
      modality: '2d',
      activeMeasurementId: null,
      activeTool: 'none',
      ui: { ...baseUi, measureSection: 'medir' },
    };
    staged(useSimStore, practicePatch, () => {
      const html = renderToStaticMarkup(createElement(MeasureTab));
      assert.match(html, /class="quick-measure-tools"/);
      assert.match(html, /data-auto-hub="one-click"/);
      assert.match(html, /Protocolo completo \(manual\)/);
      assert.doesNotMatch(html, /<h4>Automedición/);
      assert.doesNotMatch(html, /quick-study-strip/);
    });

    const examPatch: Partial<Sim> = {
      mode: 'exam',
      examFinished: false,
      modality: '2d',
      activeMeasurementId: null,
      activeTool: 'none',
      ui: { ...baseUi, measureSection: 'medir' },
    };
    staged(useSimStore, examPatch, () => {
      const html = renderToStaticMarkup(createElement(MeasureTab));
      assert.match(html, /<h4>Auto sobre vista actual<\/h4>/);
      assert.match(html, /class="exam-auto-row"/);
      assert.match(html, /<h4>Protocolo completo<\/h4>/);
      assert.match(html, /<h4>Herramientas libres · no puntúan<\/h4>/);
      assert.doesNotMatch(html, /data-auto-hub="one-click"/);
      assert.doesNotMatch(html, /view-suggested-measures/);
      assert.doesNotMatch(html, /quick-measure-tools/);
    });
  });
});
