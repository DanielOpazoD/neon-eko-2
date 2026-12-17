import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { frameBus } from '@/app/frameBus';
import { useHudStore, useSimStore } from '@/app/store';
import { baseInput } from '@/simulator/core/baseInput';
import type { SimOutput } from '@/simulator/core/protocol';
import { AR_CONTAMINATES_MITRAL } from '@/simulator/core/strip/autoMeasureSpectral';
import { DEFAULT_COLOR } from '@/simulator/doppler/color/colorDoppler';
import { OBLIQUE_A2C } from '@/simulator/measurements/simpsonPlane';
import { AcquireTab } from './console/AcquireTab';
import { AcousticOutputCard } from './console/AcousticOutputCard';
import { DopplerTab } from './console/DopplerTab';
import { ImageTab } from './console/ImageTab';
import { syncPendingMeasurementContext } from './DisplayCanvas';
import { examChamberWarning } from './display/autoMeasureOrchestrator';
import {
  runAutoDopplerTarget,
  runAutoLvotGate,
  runAutoStripMeasure,
} from './display/autoMeasurementRunners';
import { OBLIQUE_BLIND_MESSAGE } from './display/measurementGeometry';
import { handleMeasurementToolClick, type PendingMeasurement } from './display/measurementTools';
import { reviewExportInput } from './ReviewPanel';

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

function controlTag(html: string, ariaLabel: string): string {
  const esc = ariaLabel.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  const m = new RegExp(`<(?:input|button)[^>]*aria-label="${esc}"[^>]*>`).exec(html);
  assert.ok(m, `control "${ariaLabel}" not found in markup`);
  return m[0];
}

function groupButtons(html: string, ariaLabel: string): string[] {
  const esc = ariaLabel.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  const group = new RegExp(`<div class="seg" role="group" aria-label="${esc}">(.*?)</div>`).exec(
    html,
  );
  assert.ok(group, `segmented group "${ariaLabel}" not found in markup`);
  return [...group[1]!.matchAll(/<button[^>]*>/g)].map((m) => m[0]);
}

describe('R24 G3 — spectral.invert baseline polarity in auto runners', () => {
  it('mirrors LVOT gate and Doppler target baseline shifts when spectral.invert is active', async () => {
    const original = useSimStore.getState();
    const origReq = frameBus.request;
    try {
      // 1) runAutoLvotGate with invert=true pushes baseline toward +0.25 (not -0.25)
      useSimStore.setState({
        ...original,
        mode: 'sandbox',
        modality: 'pw',
        frozen: false,
        spectral: { ...original.spectral, scaleMps: 1.0, baselineShiftMps: 0, invert: true },
      });
      const resInv = await runAutoLvotGate(false, false, {
        ok: true,
        thetaRad: 0.1,
        rCm: 8.5,
        angle2dDeg: 8,
        distToAvCm: 0.6,
        lvotAreaCm2: 3.4,
      });
      assert.equal(resInv.ok, true);
      assert.equal(useSimStore.getState().spectral.baselineShiftMps, 0.25);

      // Already further shifted in the inverted headroom direction (+0.40) stays untouched
      useSimStore.getState().setSpectral({ baselineShiftMps: 0.4 });
      await runAutoLvotGate(false, false, {
        ok: true,
        thetaRad: 0.1,
        rCm: 8.5,
        angle2dDeg: 8,
        distToAvCm: 0.6,
        lvotAreaCm2: 3.4,
      });
      assert.equal(useSimStore.getState().spectral.baselineShiftMps, 0.4);

      // 2) runAutoDopplerTarget multiplies recommendedBaselineShiftMps by -1 when invert=true
      frameBus.request = async (req) => {
        if (req.kind === 'autoDopplerTarget') {
          return {
            kind: 'autoDopplerTarget',
            result: {
              ok: true,
              target: 'mitral-inflow',
              modality: 'pw',
              thetaRad: 0.05,
              rCm: 9.0,
              recommendedBaselineShiftMps: 0.35,
              summary: 'Mitral tips',
            },
          };
        }
        return null;
      };
      useSimStore.setState({
        ...original,
        mode: 'sandbox',
        modality: 'pw',
        frozen: false,
        spectral: { ...original.spectral, scaleMps: 1.0, baselineShiftMps: 0, invert: true },
      });
      const dopRes = await runAutoDopplerTarget('mitral-inflow');
      assert.equal(dopRes.ok, true);
      assert.equal(useSimStore.getState().spectral.baselineShiftMps, -0.35);
    } finally {
      frameBus.request = origReq;
      useSimStore.setState(original, true);
    }
  });
});

describe('R24 G3 — blind exam privacy in oblique chamber and strip runners', () => {
  it('replaces OBLIQUE_A2C with a neutral warning in exam mode while preserving training text in sandbox', () => {
    const original = useSimStore.getState();
    try {
      useSimStore.setState({ ...original, mode: 'exam', examFinished: false });
      const blind = examChamberWarning('oblique-a2c', OBLIQUE_A2C.message);
      assert.equal(blind, OBLIQUE_BLIND_MESSAGE);
      assert.doesNotMatch(blind, /A2C|TSVI|raíz aórtica/i);

      useSimStore.setState({ ...original, mode: 'sandbox', examFinished: false });
      assert.equal(examChamberWarning('oblique-a2c', OBLIQUE_A2C.message), OBLIQUE_A2C.message);
    } finally {
      useSimStore.setState(original, true);
    }
  });

  it('skips bestViewId short-circuit for lvot-peak-velocity and sanitizes AR contamination in active exam mode', async () => {
    const original = useSimStore.getState();
    const origHud = useHudStore.getState().hud;
    const origReq = frameBus.request;
    try {
      useSimStore.getState().setMode('exam', 'aortic-regurgitation-severe');
      useSimStore.getState().setModality('cw');
      useSimStore.getState().toggleFreeze();
      const st = useSimStore.getState();
      const cwHud = {
        frozen: true,
        frameId: 20,
        phase: 0.3,
        timeS: 2.0,
        beatIndex: 2,
        rrS: 0.85,
        sector: { width: 400, height: 220, apexX: 200, apexY: 10, pxPerCm: 20, depthCm: 16, sectorRad: 1.4, invertLR: false },
        strip: { kind: 'spectral', x: 0, y: 220, width: 400, height: 180, columns: 400, headColumn: 200, headTimeS: 2.0, secondsPerColumn: 0.005, topValue: 4, bottomValue: -4, acquisitionId: 3 },
        view: { bestViewId: 'a4c', score: 88, components: { gain: 0.9 } },
        gate: null,
        acquisition: { modality: 'cw', stripAcquisitionId: 3, caseId: st.caseId, sessionEpoch: st.sessionEpoch },
      } as unknown as SimOutput;
      useHudStore.getState().setHud(cwHud);

      const requested: string[] = [];
      let lvotFailureReason: 'no-signal' | 'mixed-lvot' = 'no-signal';
      frameBus.request = async (req) => {
        if (req.kind === 'autoMeasureStrip') {
          requested.push(req.target);
          if (req.target === 'lvot-peak-velocity') {
            return {
              kind: 'autoMeasureStrip',
              result:
                lvotFailureReason === 'mixed-lvot'
                  ? {
                      ok: false,
                      target: 'lvot-peak-velocity',
                      reason: 'mixed-lvot',
                      message:
                        'Gradiente del TSVI no estimable. La línea CW recoge insuficiencia mitral en la aurícula izquierda.',
                    }
                  : {
                      ok: false,
                      target: 'lvot-peak-velocity',
                      reason: 'no-signal',
                      message: 'Sin señal sistólica clara en la tira.',
                    },
            };
          }
          return {
            kind: 'autoMeasureStrip',
            result: {
              ok: false,
              target: req.target,
              reason: 'aortic-regurgitation',
              message: AR_CONTAMINATES_MITRAL,
            },
          };
        }
        return null;
      };

      // 1) lvot-peak-velocity in exam on bestViewId='a4c': MUST reach autoMeasureStrip instead of leaking A5C/A3C
      const lvotRes = await runAutoStripMeasure('lvot-peak-velocity');
      assert.deepEqual(requested, ['lvot-peak-velocity']);
      assert.equal(lvotRes.ok, false);
      assert.doesNotMatch(lvotRes.message, /A5C|A3C/i);

      // 1b) mixed-lvot in exam: sanitized without naming insuficiencia mitral / aurícula izquierda
      lvotFailureReason = 'mixed-lvot';
      const mixedExam = await runAutoStripMeasure('lvot-peak-velocity');
      assert.equal(mixedExam.ok, false);
      assert.equal(
        mixedExam.message,
        'Señal sistólica interferida por otro flujo; revisa la alineación del haz y repite.',
      );
      assert.doesNotMatch(mixedExam.message, /insuficiencia mitral|aurícula izquierda|flujo aórtico/i);
      lvotFailureReason = 'no-signal';

      // 2) mitral-inflow with aortic-regurgitation reason in exam: sanitized without IAo spoiler
      const mitralExam = await runAutoStripMeasure('mitral-inflow');
      assert.equal(mitralExam.ok, false);
      assert.equal(
        mitralExam.message,
        'Señal diastólica interferida por otro flujo; recoloca el volumen de muestra y repite.',
      );
      assert.doesNotMatch(mitralExam.message, /IAo|aórtic/i);

      // In sandbox, the detailed teaching warning and view short-circuit stay active
      useSimStore.getState().setMode('sandbox', 'aortic-regurgitation-severe');
      useSimStore.getState().setModality('cw');
      useSimStore.getState().toggleFreeze();
      const sb = useSimStore.getState();
      useHudStore.getState().setHud({
        ...cwHud,
        acquisition: { ...cwHud.acquisition!, caseId: sb.caseId, sessionEpoch: sb.sessionEpoch },
      });
      const mitralSandbox = await runAutoStripMeasure('mitral-inflow');
      assert.equal(mitralSandbox.ok, false);
      assert.equal(mitralSandbox.message, AR_CONTAMINATES_MITRAL);
      const lvotSandbox = await runAutoStripMeasure('lvot-peak-velocity');
      assert.equal(lvotSandbox.ok, false);
      assert.match(lvotSandbox.message, /A5C o A3C/);
    } finally {
      frameBus.request = origReq;
      useHudStore.getState().setHud(origHud);
      useSimStore.setState(original, true);
    }
  });
});

describe('R24 G3 — frozen acquisition-only disables vs postprocess controls and closed-exam total lock', () => {
  it('disables acquisition-only controls while frozen and keeps real postprocess editable until exam closes', () => {
    const sim = useSimStore.getInitialState();
    const frozenPatch: Partial<Sim> = {
      mode: 'sandbox',
      examFinished: false,
      frozen: true,
      modality: '2d',
      settings: { ...sim.settings, gainDb: 6 },
    };
    staged(useSimStore, frozenPatch, () => {
      const img = renderToStaticMarkup(createElement(ImageTab));
      // Acquisition-only -> disabled while frozen (including texture presets & Restablecer)
      const presetGroup = /<div class="preset-grid image-preset-grid" role="group" aria-label="Perfil de textura 2D">(.*?)<\/div>/.exec(img);
      assert.ok(presetGroup, 'BMODE_IMAGE_PRESETS rendered');
      const presetBtns = [...presetGroup[1]!.matchAll(/<button[^>]*>/g)].map((m) => m[0]);
      assert.ok(presetBtns.length >= 4 && presetBtns.every((b) => /\bdisabled=""/.test(b)), 'ImageTab frozen must disable BMODE_IMAGE_PRESETS');
      assert.match(img, /<button[^>]*disabled=""[^>]*>Restablecer<\/button>/, 'ImageTab frozen must disable Restablecer');
      for (const lbl of [
        'Profundidad',
        'Sector',
        'Frecuencia',
        'Armónicos (THI)',
        'Foco',
        'Persistencia',
        'Realce de bordes',
        'Reducción speckle (SRI)',
        'Compounding espacial',
      ]) {
        assert.match(controlTag(img, lbl), /\bdisabled=""/, `ImageTab frozen must disable ${lbl}`);
      }
      assert.ok(groupButtons(img, 'Densidad de líneas').every((b) => /\bdisabled=""/.test(b)));
      assert.match(img, /<button[^>]*disabled=""[^>]*>Auto-Opt \(iScan\)<\/button>/);
      // Real postprocess -> stays enabled while frozen
      for (const lbl of ['Ganancia', 'TGC banda 1', 'Zoom fino', 'Invertir izq/der', 'Rango dinámico']) {
        assert.doesNotMatch(controlTag(img, lbl), /\bdisabled=""/, `ImageTab frozen must keep ${lbl} enabled`);
      }
      for (const grp of ['Zoom HD', 'Mapa de grises', 'Tinte clínico']) {
        assert.ok(
          groupButtons(img, grp).every((b) => !/\bdisabled=""/.test(b)),
          `ImageTab frozen must keep ${grp} enabled`,
        );
      }

      // AcquireTab: contextual IVC sniff (when on subcostal-ivc) and probe disabled while frozen
      const baseProbe = useSimStore.getInitialState().probe;
      staged(useSimStore, { targetViewId: 'subcostal-ivc', probe: { ...baseProbe, u: 0, v: -9 } }, () => {
        const acq = renderToStaticMarkup(createElement(AcquireTab));
        assert.match(acq, /<button[^>]*disabled=""[^>]*>Inhalar \(VCI\)<\/button>/, 'AcquireTab frozen disables IVC sniff');
        assert.match(acq, /<button[^>]*disabled=""[^>]*>Reiniciar sonda<\/button>/);
      });

      // AcousticOutputCard: power slider disabled while frozen
      const ao = renderToStaticMarkup(createElement(AcousticOutputCard));
      assert.match(controlTag(ao, 'Potencia'), /\bdisabled=""/);
    });

    // Color Doppler frozen: scale/color gain/wall filter disabled; baseline/invert/palette/variance/2D gain enabled
    staged(useSimStore, { mode: 'sandbox', examFinished: false, frozen: true, modality: 'color' }, () => {
      const col = renderToStaticMarkup(createElement(DopplerTab));
      for (const lbl of ['Escala (Nyquist)', 'Ganancia color', 'Recepción paralela de color', 'Persistencia', 'Suavizado', 'Filtro de pared']) {
        assert.match(controlTag(col, lbl), /\bdisabled=""/, `Color frozen must disable ${lbl}`);
      }
      for (const lbl of ['Línea base', 'Ganancia 2D', 'Invertir mapa', 'Mapa de varianza']) {
        assert.doesNotMatch(controlTag(col, lbl), /\bdisabled=""/, `Color frozen must keep ${lbl} enabled`);
      }
      assert.ok(groupButtons(col, 'Paleta Doppler color').every((b) => !/\bdisabled=""/.test(b)));
    });

    // PW spectral frozen: scale/baseline/sweep/invert/HPRF/gate/cursor/WF disabled; gain/reject/stripTint enabled
    staged(useSimStore, { mode: 'sandbox', examFinished: false, frozen: true, modality: 'pw' }, () => {
      const pw = renderToStaticMarkup(createElement(DopplerTab));
      for (const lbl of ['Escala', 'Línea base', 'Invertir espectro', 'Tamaño de gate', 'Profundidad gate', 'Alta PRF (HPRF)', 'Ángulo del cursor', 'Filtro de pared']) {
        assert.match(controlTag(pw, lbl), /\bdisabled=""/, `PW frozen must disable ${lbl}`);
      }
      assert.ok(groupButtons(pw, 'Velocidad de barrido').every((b) => /\bdisabled=""/.test(b)));
      for (const lbl of ['Ganancia', 'Rechazo']) {
        assert.doesNotMatch(controlTag(pw, lbl), /\bdisabled=""/, `PW frozen must keep ${lbl} enabled`);
      }
      assert.ok(groupButtons(pw, 'Tinte independiente de la tira espectral').every((b) => !/\bdisabled=""/.test(b)));
    });

    // Closed exam: postprocess controls become disabled too
    staged(useSimStore, { mode: 'exam', examFinished: true, frozen: true, modality: '2d' }, () => {
      const img = renderToStaticMarkup(createElement(ImageTab));
      for (const lbl of ['Ganancia', 'TGC banda 1', 'Zoom fino', 'Invertir izq/der', 'Rango dinámico']) {
        assert.match(controlTag(img, lbl), /\bdisabled=""/, `Closed exam must disable ${lbl}`);
      }
      for (const grp of ['Zoom HD', 'Mapa de grises', 'Tinte clínico']) {
        assert.ok(groupButtons(img, grp).every((b) => /\bdisabled=""/.test(b)), `Closed exam must disable ${grp}`);
      }
    });

    staged(useSimStore, { mode: 'exam', examFinished: true, frozen: true, modality: 'color' }, () => {
      const col = renderToStaticMarkup(createElement(DopplerTab));
      for (const lbl of ['Línea base', 'Ganancia 2D', 'Invertir mapa', 'Mapa de varianza']) {
        assert.match(controlTag(col, lbl), /\bdisabled=""/, `Closed exam Color must disable ${lbl}`);
      }
      assert.ok(groupButtons(col, 'Paleta Doppler color').every((b) => /\bdisabled=""/.test(b)));
    });

    staged(useSimStore, { mode: 'exam', examFinished: true, frozen: true, modality: 'pw', spectral: { ...sim.spectral, audioOn: true } }, () => {
      const pw = renderToStaticMarkup(createElement(DopplerTab));
      for (const lbl of ['Ganancia', 'Rechazo', 'Audio Doppler', 'Volumen']) {
        assert.match(controlTag(pw, lbl), /\bdisabled=""/, `Closed exam PW must disable ${lbl}`);
      }
      assert.ok(groupButtons(pw, 'Tinte independiente de la tira espectral').every((b) => /\bdisabled=""/.test(b)));
    });
  });
});

describe('R24 G3 — ReviewPanel frozen export parity & DisplayCanvas pending context fixes', () => {
  it('reviewExportInput combines frozen hud.acquisition with visible frozen postprocess settings', () => {
    const acquired = baseInput({
      modality: 'color',
      settings: {
        ...baseInput().settings,
        depthCm: 14,
        sectorDeg: 75,
        gainDb: -4,
        dynamicRangeDb: 70,
        grayMap: 'clinical',
        tintMap: 'gray',
        zoom: 1,
        invertLR: false,
      },
      color: {
        ...DEFAULT_COLOR,
        scaleMps: 0.6,
        baselineShiftMps: 0.1,
        invert: false,
        palette: 'vivid',
        showVariance: false,
      },
    });
    // Live console changed acquisition knobs AND postprocess after freezing
    const live = baseInput({
      modality: '2d',
      probe: { ...acquired.probe, u: 9, rotationDeg: 55 },
      settings: {
        ...acquired.settings,
        depthCm: 22,
        sectorDeg: 95,
        gainDb: 8,
        tgcDb: [4, 2, 0, 0, 0, 0, -2, -4],
        dynamicRangeDb: 52,
        grayMap: 'high-contrast',
        tintMap: 'sepia',
        zoom: 1.5,
        invertLR: true,
      },
      color: {
        ...acquired.color,
        scaleMps: 0.9,
        baselineShiftMps: -0.24,
        invert: true,
        palette: 'ice-fire',
        showVariance: true,
      },
    });
    const frozenHud = {
      frozen: true,
      acquisition: {
        modality: acquired.modality,
        probe: acquired.probe,
        patient: acquired.patient,
        settings: acquired.settings,
        color: acquired.color,
        spectral: acquired.spectral,
        cursorThetaRad: acquired.cursorThetaRad,
        gateDepthCm: acquired.gateDepthCm,
      },
    } as unknown as SimOutput;

    const exported = reviewExportInput(live, frozenHud);
    assert.equal(exported.modality, 'color', 'keeps frozen modality');
    assert.deepEqual(exported.probe, acquired.probe, 'keeps frozen probe pose');
    assert.equal(exported.settings.depthCm, 14, 'keeps acquired depthCm');
    assert.equal(exported.settings.sectorDeg, 75, 'keeps acquired sectorDeg');
    // Visible frozen postprocess comes from live console
    assert.equal(exported.settings.gainDb, 8);
    assert.deepEqual(exported.settings.tgcDb, [4, 2, 0, 0, 0, 0, -2, -4]);
    assert.equal(exported.settings.dynamicRangeDb, 52);
    assert.equal(exported.settings.grayMap, 'high-contrast');
    assert.equal(exported.settings.tintMap, 'sepia');
    assert.equal(exported.settings.zoom, 1.5);
    assert.equal(exported.settings.invertLR, true);
    // Color acquisition locked, presentation postprocess live, internal flipSign stripped
    assert.equal(exported.color.scaleMps, 0.6);
    assert.equal(exported.color.baselineShiftMps, -0.24);
    assert.equal(exported.color.invert, true);
    assert.equal(exported.color.palette, 'ice-fire');
    assert.equal(exported.color.showVariance, true);
    assert.equal('flipSign' in exported.color, false);

    // Unfrozen returns live input directly
    assert.equal(reviewExportInput(live, { ...frozenHud, frozen: false }), live);
  });

  it('clears slope ghost seed when mitral-e is deleted and preserves M-mode strip calipers across 2D cine scrubs', () => {
    const previous = useSimStore.getState();
    try {
      useSimStore.getState().setMode('sandbox');
      useSimStore.getState().loadCase('normal-excellent-window');
      useSimStore.getState().setModality('pw');
      const st0 = useSimStore.getState();
      const pwStrip = {
        kind: 'spectral' as const,
        x: 0,
        y: 260,
        width: 400,
        height: 200,
        columns: 400,
        headColumn: 200,
        headTimeS: 5,
        secondsPerColumn: 0.005,
        topValue: 1.5,
        bottomValue: -0.5,
        acquisitionId: 7,
      };
      const pwHud = {
        frozen: true,
        frameId: 30,
        phase: 0.6,
        timeS: 5,
        beatIndex: 4,
        rrS: 0.85,
        sector: { width: 400, height: 260, apexX: 200, apexY: 10, pxPerCm: 20, depthCm: 16, sectorRad: 1.4, invertLR: false },
        strip: pwStrip,
        view: { bestViewId: 'a4c', score: 92, components: { gain: 0.9 } },
        gate: null,
        acquisition: { modality: 'pw', stripAcquisitionId: 7, caseId: st0.caseId, sessionEpoch: st0.sessionEpoch },
      } as unknown as SimOutput;

      // 1) Place mitral-e, arm mitral-dt (slope) -> seeded automatically
      const pend: PendingMeasurement = { points: [] };
      useSimStore.getState().setActiveMeasurement('mitral-e');
      handleMeasurementToolClick({ x: 100, y: 340 }, 1, pwHud, pend, () => {});
      const eId = useSimStore.getState().measurements.at(-1)!.id;
      useSimStore.getState().setActiveMeasurement('mitral-dt');
      syncPendingMeasurementContext(pend, useSimStore.getState(), pwHud);
      assert.equal(pend.points.length, 1, 'slope seeded from mitral-e');
      assert.ok(Math.abs(pend.points[0]!.x - 100) < 1e-6 && Math.abs(pend.points[0]!.y - 340) < 1e-6);

      // Backspace drops seed and does NOT re-seed while mitral-e still exists
      pend.points.pop();
      syncPendingMeasurementContext(pend, useSimStore.getState(), pwHud);
      assert.deepEqual(pend.points, []);

      // Re-arm and re-seed, then delete mitral-e -> ghost seed is immediately cleared!
      pend.context = undefined;
      syncPendingMeasurementContext(pend, useSimStore.getState(), pwHud);
      assert.equal(pend.points.length, 1);
      useSimStore.getState().removeMeasurement(eId);
      syncPendingMeasurementContext(pend, useSimStore.getState(), pwHud);
      assert.deepEqual(pend.points, [], 'deleting mitral-e must clear the ghost slope seed');

      // 2) M-mode caliper placed on strip survives redraw + 2D cine scrub (frameId 40 -> 41)
      useSimStore.getState().setModality('m-mode');
      useSimStore.getState().setActiveMeasurement('lv-edd');
      const mStrip = { ...pwStrip, kind: 'm-mode' as const, topValue: 0, bottomValue: 16, acquisitionId: 9 };
      const mHud40 = {
        ...pwHud,
        frameId: 40,
        strip: mStrip,
        acquisition: { modality: 'm-mode', stripAcquisitionId: 9, caseId: st0.caseId, sessionEpoch: st0.sessionEpoch },
      } as unknown as SimOutput;
      const mHud41 = { ...mHud40, frameId: 41 } as SimOutput;

      const mPend: PendingMeasurement = { points: [] };
      syncPendingMeasurementContext(mPend, useSimStore.getState(), mHud40);
      handleMeasurementToolClick({ x: 140, y: 320 }, 1, mHud40, mPend, () => {});
      assert.equal(mPend.points.length, 1);
      assert.ok(mPend.captureStrip, 'M-mode caliper stores captureStrip');
      syncPendingMeasurementContext(mPend, useSimStore.getState(), mHud40);
      assert.equal(mPend.points.length, 1, 'initial redraw must keep first M-mode strip click');
      syncPendingMeasurementContext(mPend, useSimStore.getState(), mHud41);
      assert.equal(mPend.points.length, 1, 'scrubbing 2D cine frameId must NOT erase M-mode strip caliper');

      // Whereas a 2D sector caliper on M-mode clears when frameId changes
      const sectorPend: PendingMeasurement = { points: [] };
      syncPendingMeasurementContext(sectorPend, useSimStore.getState(), mHud40);
      handleMeasurementToolClick({ x: 200, y: 120 }, 1, mHud40, sectorPend, () => {});
      assert.equal(sectorPend.points.length, 1);
      assert.equal(sectorPend.captureStrip, undefined);
      syncPendingMeasurementContext(sectorPend, useSimStore.getState(), mHud41);
      assert.equal(sectorPend.points.length, 0, '2D sector caliper must clear when 2D frame changes');
    } finally {
      useSimStore.setState(previous, true);
    }
  });
});
