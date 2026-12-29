import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { describe, it } from 'node:test';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { useHudStore, useSimStore } from '@/app/store';
import { Structure } from '@/simulator/anatomy/tissue';
import type { PhaseMarks, SimOutput } from '@/simulator/core/protocol';
import { DEFAULT_COLOR } from '@/simulator/doppler/color/colorDoppler';
import { spectralDefaultsFor } from '@/simulator/doppler/spectral/spectrum';
import { MEASUREMENT_SPECS } from '@/simulator/measurements/protocol';
import type { Measurement } from '@/simulator/measurements/types';
import type { ImagingModality } from '@/simulator/renderer/types';
import { AcquireTab } from './console/AcquireTab';
import { DopplerTab } from './console/DopplerTab';
import { ImageTab } from './console/ImageTab';
import { frozenImageSpecs } from './console/measureContext';
import { MeasureTab } from './console/MeasureTab';
import { FrozenMeasureStrip, frozenAutoActionFor } from './display/FrozenMeasureStrip';
import { ImageHud } from './ImageHud';
import { ModeBar } from './ModeBar';
import { PresetViews } from './PresetViews';
import { TopBar, TopMenuContent } from './TopBar';
import { TorsoView } from './TorsoView';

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

const MARKS: PhaseMarks = {
  ejectionStart: 0.08,
  ejectionEnd: 0.38,
  endSystole: 0.38,
  mitralOpen: 0.45,
  eEnd: 0.68,
  aStart: 0.82,
  aEnd: 0.96,
  hasAWave: true,
};

function specOf(id: string) {
  const found = MEASUREMENT_SPECS.find((m) => m.id === id);
  assert.ok(found, `missing spec ${id}`);
  return found;
}

function makeHud(
  viewId: string,
  modality: ImagingModality,
  phase = 0.0,
  extra: Partial<SimOutput> = {},
): SimOutput {
  const isStrip = modality !== '2d' && modality !== 'color';
  return {
    frozen: true,
    frameId: 33,
    phase,
    timeS: 2.0,
    beatIndex: 2,
    rrS: 0.9,
    cineLength: 30,
    cineWindow: { startS: 1.0, endS: 2.5, frameS: 2.0 },
    sector: { width: 640, height: 480, apexX: 320, apexY: 16, pxPerCm: 24, depthCm: 16, sectorRad: 1.4, invertLR: false },
    strip: isStrip
      ? {
          kind: modality === 'm-mode' ? 'm-mode' : modality === 'cmm' ? 'cmm' : 'spectral',
          x: 0,
          y: 260,
          width: 640,
          height: 220,
          columns: 640,
          headColumn: 400,
          headTimeS: 2.0,
          topValue: modality === 'cw' ? 5.0 : 1.2,
          bottomValue: modality === 'cw' ? -5.0 : -1.2,
          secondsPerColumn: 0.005,
        }
      : { kind: null, x: 0, y: 480, width: 640, height: 0, columns: 0, headColumn: 0, topValue: 0, bottomValue: 0, secondsPerColumn: 0.005 },
    view: { bestViewId: viewId, score: 94, components: { gain: 0.9 } },
    gate: null,
    acquisition: {
      modality,
      caseId: 'normal-excellent-window',
      sessionEpoch: 1,
      probe: { u: 2.5, v: 0.5, rotationDeg: 0, tiltDeg: 0, rockDeg: 0, pressure: 0.7 },
      color: { ...DEFAULT_COLOR },
      spectral: spectralDefaultsFor(modality === 'cw' || modality === 'tdi' ? modality : 'pw'),
      phaseMarks: MARKS,
    },
    ...extra,
  } as unknown as SimOutput;
}

describe('R68 · Minimalist 1-click UX (docked ModeBar, FrozenMeasureStrip Auto, direct TopBar, clean Console & Torso)', () => {
  it('docks live contextual acquisition controls inline inside ModeBar across all 7 modalities, active exam, frozen, and closed exam', () => {
    const baseUi = useSimStore.getInitialState().ui;
    const baseAmm = useSimStore.getInitialState().anatomicalMmode;

    // 2D live: Prof., Gan. with dB unit, Auto, 2×
    staged(useSimStore, { mode: 'sandbox', modality: '2d', frozen: false, ui: { ...baseUi, showTorso: true } }, () => {
      const html = renderToStaticMarkup(createElement(ModeBar, { onShowStudy: () => {} }));
      assert.match(html, /class="quick-bar docked"/);
      assert.match(html, />Prof\.<\/span>/);
      assert.match(html, /-?\+?\d+ dB<\/span>/, 'docked gain keeps explicit dB unit for narrow viewports');
      assert.match(html, />Auto<\/button>/);
      assert.match(html, />2×<\/button>/);
    });

    // Color & CMM live: Escala, Base, Gan. dB, 2× (+ Sweep in CMM)
    for (const mod of ['color', 'cmm'] as const) {
      staged(useSimStore, { mode: 'sandbox', modality: mod, frozen: false }, () => {
        const html = renderToStaticMarkup(createElement(ModeBar, { onShowStudy: () => {} }));
        assert.match(html, /class="quick-bar docked"/);
        assert.match(html, />Escala<\/span>/);
        assert.match(html, />Base<\/span>/);
        assert.match(html, /-?\+?\d+ dB<\/span>/);
        if (mod === 'cmm') assert.match(html, /Velocidad de barrido/);
        else assert.doesNotMatch(html, /Velocidad de barrido/);
      });
    }

    // M-mode live: 1-click AMM toggle directly in ModeBar (and Angle stepper once enabled)
    staged(useSimStore, { mode: 'sandbox', modality: 'm-mode', frozen: false, anatomicalMmode: { ...baseAmm, enabled: false } }, () => {
      const html = renderToStaticMarkup(createElement(ModeBar, { onShowStudy: () => {} }));
      assert.match(html, /class="quick-bar docked"/);
      assert.match(html, />AMM<\/button>/);
      assert.doesNotMatch(html, />Áng\.<\/span>/);
    });
    staged(useSimStore, { mode: 'sandbox', modality: 'm-mode', frozen: false, anatomicalMmode: { ...baseAmm, enabled: true, angleDeg: 15 } }, () => {
      const html = renderToStaticMarkup(createElement(ModeBar, { onShowStudy: () => {} }));
      assert.match(html, /aria-pressed="true"[^>]*>AMM<\/button>/);
      assert.match(html, />Áng\.<\/span>/);
    });

    // PW, CW, TDI live: Scale, Baseline, Gain dB, Auto, Inv, Audio icon, Sweep
    for (const mod of ['pw', 'cw', 'tdi'] as const) {
      staged(useSimStore, { mode: 'sandbox', modality: mod, frozen: false }, () => {
        const html = renderToStaticMarkup(createElement(ModeBar, { onShowStudy: () => {} }));
        assert.match(html, /class="quick-bar docked"/);
        assert.match(html, /aria-label="Activar audio Doppler"/);
        assert.match(html, />Inv<\/button>/);
        assert.match(html, />Auto<\/button>/);
        assert.match(html, /Velocidad de barrido/);
      });
    }

    // Active live exam keeps standard scanner knobs; closed exam hides them completely
    staged(useSimStore, { mode: 'exam', examFinished: false, frozen: false, modality: '2d' }, () => {
      const html = renderToStaticMarkup(createElement(ModeBar, { onShowStudy: () => {} }));
      assert.match(html, /class="quick-bar docked"/);
    });
    staged(useSimStore, { mode: 'exam', examFinished: true, frozen: false, modality: '2d' }, () => {
      const html = renderToStaticMarkup(createElement(ModeBar, { onShowStudy: () => {} }));
      assert.doesNotMatch(html, /class="quick-bar docked"/);
    });
  });

  it('surfaces in-place 1-click Auto in FrozenMeasureStrip and blocks mismatched gates, Color, CMM and exam', () => {
    // In-place measurable actions across 2D, PW, CW, M-mode
    assert.equal(frozenAutoActionFor([specOf('lv-edd'), specOf('ivsd')], makeHud('plax', '2d', 0), '2d', true)?.id, 'plax-all');
    assert.equal(frozenAutoActionFor([specOf('lv-esv-simpson'), specOf('la-volume')], makeHud('a4c', '2d', 0.38), '2d', true)?.id, 'lv-a4c');
    assert.equal(frozenAutoActionFor([specOf('la-volume')], makeHud('a4c', '2d', 0.45), '2d', true)?.id, 'la-a4c');
    assert.equal(frozenAutoActionFor([specOf('lv-esv-simpson')], makeHud('a2c', '2d', 0.38), '2d', true)?.id, 'lv-a2c');
    assert.equal(frozenAutoActionFor([specOf('av-vti'), specOf('av-vmax')], makeHud('a5c', 'cw', 0.2), 'cw', true)?.id, 'av-vti');
    const arGate = {
      structure: Structure.AorticValve,
      lineStructures: [Structure.Lvot, Structure.AorticValve],
      depthCm: 9,
      angleDeg: 10,
      hasFlow: true,
    } as unknown as SimOutput['gate'];
    assert.equal(frozenAutoActionFor([specOf('ar-vmax'), specOf('ar-pht')], makeHud('a3c', 'cw', 0.6, { gate: arGate }), 'cw', true)?.id, 'ar-pht');
    assert.equal(frozenAutoActionFor([specOf('ar-vmax'), specOf('ar-pht')], makeHud('a3c', 'cw', 0.6, { gate: null }), 'cw', true), null);
    assert.equal(frozenAutoActionFor([specOf('mitral-e'), specOf('mitral-a')], makeHud('a4c', 'pw', 0.6), 'pw', true)?.id, 'mitral-ea');
    assert.equal(frozenAutoActionFor([specOf('tapse')], makeHud('rv-focused', 'm-mode', 0.2), 'm-mode', true)?.id, 'tapse');
    assert.equal(frozenAutoActionFor([specOf('rvot-acceleration-time')], makeHud('psax-av', 'pw', 0.2), 'pw', true)?.id, 'rvot-at');

    // Blocker #2 regression locks:
    // 1) A4C CW mitral stenosis where mitral-e precedes mitral-vti -> skips PW-only mitral-ea and picks mitral-mean-gradient via mitral-vti!
    const msCwHud = makeHud('a4c', 'cw', 0.6);
    assert.equal(
      frozenAutoActionFor([specOf('mitral-e'), specOf('mitral-vti'), specOf('mitral-pht')], msCwHud, 'cw', true)?.id,
      'mitral-mean-gradient',
    );
    // 2) A5C PW HOCM where lvot-peak-velocity precedes lvot-vti -> skips CW-only/acquiring lvot-peak-velocity and picks lvot-vti!
    const hocmPwHud = makeHud('a5c', 'pw', 0.2);
    assert.equal(
      frozenAutoActionFor([specOf('lvot-peak-velocity'), specOf('lvot-vti')], hocmPwHud, 'pw', true)?.id,
      'lvot-vti',
    );
    // 3) End-to-end frozenImageSpecs -> frozenAutoActionFor on PLAX 2D
    const plaxHud = makeHud('plax', '2d', 0.0);
    const plaxSpecs = frozenImageSpecs([], plaxHud, true, ['lv-edd', 'ivsd', 'lvpwd']);
    assert.equal(frozenAutoActionFor(plaxSpecs, plaxHud, '2d', true)?.id, 'plax-all');

    // The overlay reads a single acquisition, even when the practice tile compares multiple windows.
    for (const [id, action, view, mode, structure] of [
      ['e-prime-septal', 'tdi-septal', 'a4c', 'tdi', Structure.LvWallSeptal],
      ['e-prime-lateral', 'tdi-lateral', 'a4c', 'tdi', Structure.LvWallLateral],
      ['tr-vmax', 'tr-vmax', 'a4c', 'cw', Structure.TricuspidValve],
      ['lvot-peak-velocity', 'lvot-peak-velocity', 'a5c', 'cw', Structure.Lvot],
      ['mr-vmax', 'mr-cw', 'a4c', 'cw', Structure.LaCavity],
      ['mr-vti', 'mr-cw', 'a3c', 'cw', Structure.MitralPosterior],
    ] as const) {
      const gate = { ...arGate!, structure, lineStructures: [structure] };
      const frame = makeHud(view, mode, 0.2, { gate });
      const specs = [specOf(id)];
      assert.equal(frozenAutoActionFor(specs, frame, mode, true)?.id, action);
      assert.equal(frozenAutoActionFor(specs, { ...frame, gate: null }, mode, true), null);
      assert.equal(frozenAutoActionFor(specs, { ...frame, gate: { ...gate, structure: Structure.Lung, lineStructures: [Structure.Lung] } }, mode, true), null);
      assert.equal(frozenAutoActionFor(specs, frame, mode, false), null);
      assert.equal(frozenAutoActionFor(specs, frame, 'color', true), null);
      assert.equal(frozenAutoActionFor(specs, frame, 'cmm', true), null);
    }
    const ivc = makeHud('subcostal-ivc', '2d');
    assert.equal(frozenAutoActionFor([specOf('ivc-diameter')], ivc, '2d', true)?.id, 'ivc-full');
    assert.equal(frozenAutoActionFor([specOf('ivc-diameter')], ivc, '2d', false), null);
    assert.equal(frozenAutoActionFor([specOf('mr-pisa-radius')], makeHud('a4c', 'color', 0.2), 'color', true), null);
    assert.equal(frozenAutoActionFor([specOf('lv-edd')], makeHud('a4c', '2d', 0.0), '2d', true), null);
    assert.equal(frozenAutoActionFor([specOf('lv-edd')], makeHud('plax', '2d', 0.0), '2d', false), null);

    // Rendered FrozenMeasureStrip on frozen PLAX 2D shows Auto PLAX completo + manual calipers
    staged(
      useSimStore,
      { mode: 'sandbox', examFinished: false, modality: '2d', frozen: true, activeTool: 'none', caseId: 'normal-excellent-window', measurements: [] },
      () =>
        staged(useHudStore, { hud: plaxHud }, () => {
          const html = renderToStaticMarkup(createElement(FrozenMeasureStrip));
          assert.match(html, /data-auto-frozen="plax-all"/);
          assert.match(html, /Auto PLAX completo/);
          assert.match(html, /DTDVI/);
        }),
    );

    // Hidden when blind exam, examClosed, or an active manual tool is armed
    for (const patch of [
      { mode: 'exam' as const, examFinished: false, activeTool: 'none' as const },
      { mode: 'exam' as const, examFinished: true, activeTool: 'none' as const },
      { mode: 'sandbox' as const, examFinished: false, activeTool: 'caliper' as const },
    ]) {
      staged(
        useSimStore,
        { ...patch, modality: '2d', frozen: true, caseId: 'normal-excellent-window', measurements: [] },
        () =>
          staged(useHudStore, { hud: plaxHud }, () => {
            assert.equal(renderToStaticMarkup(createElement(FrozenMeasureStrip)), '');
          }),
      );
    }
  });

  it('gives TopBar 1-click Informe (with count badge) & Sala oscura while syncing .hud-tl strictly with ui.minimal', () => {
    const baseUi = useSimStore.getInitialState().ui;
    const dummy = { id: 'm1' } as Measurement;

    staged(useSimStore, { mode: 'sandbox', measurements: [dummy, dummy], captures: [], wallMotionReadings: [], ui: { ...baseUi, screen: 'simulator', roomMode: false, minimal: false } }, () => {
      const html = renderToStaticMarkup(createElement(TopBar));
      assert.match(html, /class="topbar-report-btn has-items"/);
      assert.match(html, /topbar-report-badge">2<\/span>/);
      assert.match(html, /aria-label="Activar modo sala oscura"[^>]*aria-pressed="false"/);
    });

    staged(useSimStore, { mode: 'sandbox', ui: { ...baseUi, screen: 'report', roomMode: true, minimal: false } }, () => {
      const bar = renderToStaticMarkup(createElement(TopBar));
      assert.match(bar, /topbar-report-btn active/);
      assert.match(bar, /aria-label="Cambiar a tema claro"[^>]*aria-pressed="true"/);

      // Dark room without classroom minimal mode does NOT duplicate the case title over the image
      const hudHtml = renderToStaticMarkup(createElement(ImageHud));
      assert.doesNotMatch(hudHtml, /class="hud-box hud-tl"/);
    });

    staged(useSimStore, { mode: 'sandbox', ui: { ...baseUi, screen: 'simulator', roomMode: true, minimal: true } }, () => {
      const hudHtml = renderToStaticMarkup(createElement(ImageHud));
      assert.match(hudHtml, /class="hud-box hud-tl"/, 'classroom minimal projection keeps on-image case title');
    });

    // TopMenuContent stays compact without duplicate Informe or Sala oscura
    const menu = renderToStaticMarkup(createElement(TopMenuContent, { recording: false, setRecording: () => {}, close: () => {} }));
    assert.doesNotMatch(menu, />Informe/);
    assert.doesNotMatch(menu, /Modo sala oscura/);
    assert.match(menu, /Estudio y capturas/);
  });

  it('streamlines Vistas, Ajustes headers, Medir cancel/footer, Torso stage/badge avoidance, and CSS contracts', () => {
    const baseUi = useSimStore.getInitialState().ui;
    const dummy = {
      id: 'm1',
      kind: 'linear',
      measurementId: 'lv-edd',
      label: 'DTDVI',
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
    } as Measurement;

    // PresetViews omits redundant «Vistas» heading; AcquireTab surfaces CaseCard directly & hides objectives in exam
    staged(useSimStore, { mode: 'sandbox', examFinished: false, caseId: 'normal-excellent-window' }, () => {
      const pv = renderToStaticMarkup(createElement(PresetViews));
      assert.doesNotMatch(pv, /<h4>Vistas/);
      const acq = renderToStaticMarkup(createElement(AcquireTab));
      assert.match(acq, /case-brief-section[^>]*aria-label="Historia clínica"/);
      assert.match(acq, /data-case-card/);
      assert.match(acq, /Objetivos/);
      assert.match(acq, /Ajuste manual de sonda/);
    });
    staged(useSimStore, { mode: 'exam', examFinished: false, caseId: 'aortic-stenosis-severe' }, () => {
      const acq = renderToStaticMarkup(createElement(AcquireTab));
      assert.match(acq, /data-case-card/);
      assert.doesNotMatch(acq, /Objetivos/, 'blind exam must hide learning objectives inside visible CaseCard');
    });

    // ImageTab & DopplerTab place primary actions in the section header; plain Section without actions keeps bare <h4>
    staged(useSimStore, { mode: 'sandbox', modality: '2d', frozen: false }, () => {
      const html = renderToStaticMarkup(createElement(ImageTab));
      assert.match(html, /class="section-actions"[^>]*>.*Auto-Opt<\/button><\/span><\/h4>/);
    });
    staged(useSimStore, { mode: 'sandbox', modality: 'pw', frozen: false }, () => {
      const html = renderToStaticMarkup(createElement(DopplerTab));
      assert.match(html, /class="section-actions"[^>]*>.*Auto-escala<\/button><\/span><\/h4>/);
    });
    staged(useSimStore, { mode: 'sandbox', modality: 'color', colorBoxCustom: false, frozen: false }, () => {
      const html = renderToStaticMarkup(createElement(DopplerTab));
      assert.doesNotMatch(html, /class="section-actions"/, 'Color Doppler without custom box renders no empty section-actions');
    });

    // MeasureTab renders Cancel button when capturing and quick Estudio/Informe footer when measurements exist
    staged(useSimStore, { mode: 'sandbox', modality: '2d', activeTool: 'caliper', activeMeasurementId: null, ui: { ...baseUi, measureSection: 'medir' } }, () => {
      const html = renderToStaticMarkup(createElement(MeasureTab));
      assert.match(html, /Midiendo.*>Cancelar<\/button>/);
    });
    staged(useSimStore, { mode: 'sandbox', modality: '2d', activeTool: 'none', activeMeasurementId: null, measurements: [dummy], ui: { ...baseUi, measureSection: 'medir' } }, () => {
      const html = renderToStaticMarkup(createElement(MeasureTab));
      assert.match(html, /class="measure-study-footer"/);
      assert.match(html, />Estudio \(1\)<\/button>/);
      assert.match(html, />Informe →<\/button>/);
    });

    // TorsoView wraps 3D viewport + gesture + dial inside .torso-stage across live/frozen & split/unsplit
    for (const [split, frozen] of [
      [true, false],
      [false, false],
      [true, true],
    ] as const) {
      staged(useSimStore, { mode: 'sandbox', ui: { ...baseUi, navSplit: split } }, () =>
        staged(useHudStore, { hud: frozen ? makeHud('plax', '2d') : null }, () => {
          const html = renderToStaticMarkup(createElement(TorsoView));
          assert.match(html, /class="torso-stage"/);
          if (frozen) assert.doesNotMatch(html, /class="torso-gesture"/);
          else assert.match(html, /class="torso-gesture"/);
        }),
      );
    }

    // Source/CSS contracts: discoverable .img-seg, bottom-right .torso-tools & navigatorScene badge avoidance,
    // no justify-content: space-between on .section h4, 30x30 specificity on topbar-room-btn, minimal sync on DisplayCanvas & aiSegOverlay
    const stylesDir = path.resolve(import.meta.dirname, '../app/styles');
    const interactions = readFileSync(path.join(stylesDir, 'interactions-v2.css'), 'utf8');
    const rail = readFileSync(path.join(stylesDir, 'rail-responsive-report.css'), 'utf8');
    const consoleCss = readFileSync(path.join(stylesDir, 'console-display.css'), 'utf8');
    const navSrc = readFileSync(path.resolve(import.meta.dirname, './navigator/navigatorScene.ts'), 'utf8');
    const canvasSrc = readFileSync(path.resolve(import.meta.dirname, './DisplayCanvas.tsx'), 'utf8');
    const aiSrc = readFileSync(path.resolve(import.meta.dirname, './display/aiSegOverlay.ts'), 'utf8');

    assert.match(interactions, /\.img-seg:not\(\.on\)\s*\{\s*opacity:\s*0\.[5-9]/);
    assert.match(rail, /\.torso-tools\s*\{[^}]*bottom:\s*8px;[^}]*right:\s*8px;/);
    assert.match(consoleCss, /button\.icon-btn\.topbar-room-btn\s*\{[^}]*width:\s*30px;[^}]*height:\s*30px;/);
    assert.doesNotMatch(consoleCss, /\.section h4\s*\{[^}]*justify-content:\s*space-between/);
    assert.match(consoleCss, /\.section-actions\s*\{[^}]*margin-left:\s*auto;/);
    assert.match(navSrc, /sx \+ bw > dialSafeLeft && sy \+ bh > dialSafeTop/);
    assert.match(canvasSrc, /next\.ui\.minimal !== prev\.ui\.minimal/);
    assert.match(aiSrc, /drawAiBadge\(ctx, badge, hud, st\.ui\.minimal, settings\)/);
  });
});
