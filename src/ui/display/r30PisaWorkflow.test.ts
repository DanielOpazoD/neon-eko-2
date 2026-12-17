import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { useHudStore, useSimStore } from '@/app/store';
import {
  PISA_TARGET_VA_MPS,
  pisaBaselineShiftMps,
  pisaLiveBoxPatch,
} from '@/app/store/acquisitionSlice';
import { colorPisaAliasingVelocityMps } from '@/clinical/formulas';
import { acquisitionLimits } from '@/simulator/core/acquisitionInput';
import { resolveFrozenColorSettings } from '@/simulator/core/acquisitionKeys';
import type { PhaseMarks, SimOutput } from '@/simulator/core/protocol';
import { colorBoxForView, DEFAULT_COLOR } from '@/simulator/doppler/color/colorDoppler';
import { DopplerTab } from '../console/DopplerTab';
import {
  ColorBoxNotice,
  derivePisaCue,
  frozenPisaFeedbackKey,
  isSystolicPisaFrame,
} from './ColorBoxNotice';
import { FrozenMeasureStrip } from './FrozenMeasureStrip';

type Sim = ReturnType<typeof useSimStore.getInitialState>;
type HudState = ReturnType<typeof useHudStore.getInitialState>;

const STANDARD_MARKS: PhaseMarks = {
  ejectionStart: 0.08,
  ejectionEnd: 0.38,
  endSystole: 0.38,
  mitralOpen: 0.45,
  eEnd: 0.68,
  aStart: 0.82,
  aEnd: 0.96,
  hasAWave: true,
};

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

function makeFrozenColorHud(opts: {
  phase: number;
  scaleMps?: number;
  baselineShiftMps?: number;
  invert?: boolean;
  viewId?: string;
  mitralNeck?: SimOutput['mitralNeck'];
  phaseMarks?: PhaseMarks;
  caseId?: string;
  sessionEpoch?: number;
}): SimOutput {
  const scaleMps = opts.scaleMps ?? 0.66;
  const baselineShiftMps = opts.baselineShiftMps ?? 0;
  const invert = opts.invert ?? false;
  return {
    frozen: true,
    frameId: 42,
    phase: opts.phase,
    timeS: 2.2,
    beatIndex: 2,
    rrS: 0.85,
    cineLength: 1,
    cineWindow: { startS: 1.5, endS: 2.5 },
    mitralNeck: opts.mitralNeck,
    sector: {
      width: 640,
      height: 480,
      apexX: 320,
      apexY: 16,
      pxPerCm: 24,
      depthCm: 18,
      sectorRad: (80 * Math.PI) / 180,
      invertLR: false,
    },
    strip: {
      kind: null,
      x: 0,
      y: 480,
      width: 640,
      height: 0,
      topValue: 0,
      bottomValue: 0,
      secondsPerColumn: 0.005,
    },
    view: opts.viewId ? { bestViewId: opts.viewId, score: 90, components: { gain: 0.9 } } : null,
    gate: null,
    acquisition: {
      modality: 'color',
      caseId: opts.caseId ?? 'hfref-severe-mr',
      sessionEpoch: opts.sessionEpoch ?? 1,
      color: { ...DEFAULT_COLOR, scaleMps, baselineShiftMps, invert },
      phaseMarks: opts.phaseMarks ?? STANDARD_MARKS,
    },
  } as unknown as SimOutput;
}

describe('R30.2 — Flujo clínico «Preparar PISA» en Doppler Color', () => {
  it('computes signed baseline shift for Va ≈ 38 cm/s across scales & invert, strictly clamped to ±0.8·scale', () => {
    for (const scale of [0.15, 0.25, 0.38, 0.5, 0.6, 0.66, 0.68, 0.8, 1.2]) {
      for (const invert of [false, true]) {
        const shift = pisaBaselineShiftMps(scale, invert);
        assert.ok(
          Math.abs(shift) <= 0.8 * scale + 1e-12,
          `scale=${scale} invert=${invert}: |shift|=${Math.abs(shift)} must stay <= 0.8*scale`,
        );
        const va = colorPisaAliasingVelocityMps({ scaleMps: scale, baselineShiftMps: shift, invert });
        if (scale >= 0.25) {
          assert.ok(
            Math.abs(va - PISA_TARGET_VA_MPS) <= 0.015,
            `scale=${scale} invert=${invert}: expected Va ≈ 0.38, got ${va}`,
          );
        } else {
          assert.ok(va >= 0.25 && va <= 0.4, `scale=${scale} invert=${invert}: expected clamped Va in [0.25,0.40], got ${va}`);
        }
      }
    }
    assert.equal(pisaBaselineShiftMps(0.68, false), 0.3);
    assert.equal(pisaBaselineShiftMps(0.68, true), -0.3);
    assert.equal(pisaBaselineShiftMps(0.66, false), 0.28);
    assert.equal(pisaBaselineShiftMps(0.66, true), -0.28);
    assert.ok(Object.is(pisaBaselineShiftMps(0.38, true), 0), 'zero shift must never be -0');
  });

  it('prepares PISA live on A4C/A3C/PLAX, prefers live hud.view.bestViewId over stale targetViewId, and respects invert & deep PRF scale', () => {
    const orig = useSimStore.getState();
    const origHud = useHudStore.getState().hud;
    try {
      useSimStore.getState().setMode('sandbox');
      useSimStore.getState().loadCase('hfref-severe-mr');
      useSimStore.getState().setModality('color');
      // Learner started on PLAX (stale targetViewId='plax'), manually navigated probe to A4C (hud.view.bestViewId='a4c')
      const liveA4cHud = {
        frozen: false,
        view: { bestViewId: 'a4c', score: 91, components: { gain: 0.9 } },
      } as unknown as SimOutput;
      useHudStore.getState().setHud(liveA4cHud);
      useSimStore.setState({
        targetViewId: 'plax',
        presetAnim: null,
        settings: { ...useSimStore.getState().settings, depthCm: 18, sectorDeg: 80 },
        color: {
          ...DEFAULT_COLOR,
          boxRMinCm: 6.0,
          boxRMaxCm: 10.5,
          boxThetaMinRad: -0.12,
          boxThetaMaxRad: 0.12,
          scaleMps: 0.68,
          baselineShiftMps: 0,
          invert: false,
        },
        colorBoxCustom: true,
      });

      assert.equal(useSimStore.getState().preparePisa(liveA4cHud), true);
      const after = useSimStore.getState();
      assert.equal(after.pisaPrepared, true);
      // Must apply A4C preset bounds (not stale PLAX bounds)
      const a4cPreset18 = colorBoxForView('a4c', 18, (80 * Math.PI) / 180);
      const plaxPreset18 = colorBoxForView('plax', 18, (80 * Math.PI) / 180);
      assert.notEqual(a4cPreset18.boxThetaMaxRad, plaxPreset18.boxThetaMaxRad);
      assert.equal(after.color.boxRMinCm, a4cPreset18.boxRMinCm);
      assert.equal(after.color.boxRMaxCm, a4cPreset18.boxRMaxCm);
      assert.equal(after.color.boxThetaMinRad, a4cPreset18.boxThetaMinRad);
      assert.equal(after.color.boxThetaMaxRad, a4cPreset18.boxThetaMaxRad);

      const effScale = acquisitionLimits(after).color.scaleMps;
      const va = colorPisaAliasingVelocityMps({ ...after.color, scaleMps: effScale });
      assert.ok(va >= 0.35 && va <= 0.4, `Expected live deep A4C Va in [0.35, 0.40], got ${va}`);
      assert.ok(after.color.baselineShiftMps > 0, 'uninverted MR PISA shift must be positive');

      // Already-wider box must not shrink or jump
      const wideBox = {
        ...after.color,
        boxRMinCm: 2.0,
        boxRMaxCm: 17.0,
        boxThetaMinRad: -0.58,
        boxThetaMaxRad: 0.55,
      };
      assert.equal(pisaLiveBoxPatch(wideBox, 'a4c', 18, 80), null);

      // Inverted live Color shifts baseline negative and lands on Va ≈ 0.38 m/s
      useSimStore.setState({
        color: { ...after.color, baselineShiftMps: 0, invert: true },
      });
      assert.equal(useSimStore.getState().preparePisa(liveA4cHud), true);
      const afterInv = useSimStore.getState();
      assert.ok(afterInv.color.baselineShiftMps < 0, 'inverted MR PISA shift must be negative');
      const vaInv = colorPisaAliasingVelocityMps({
        ...afterInv.color,
        scaleMps: acquisitionLimits(afterInv).color.scaleMps,
      });
      assert.ok(vaInv >= 0.35 && vaInv <= 0.4, `Expected inverted live Va in [0.35, 0.40], got ${vaInv}`);
    } finally {
      useHudStore.getState().setHud(origHud);
      useSimStore.setState(orig, true);
    }
  });

  it('resets pisaPrepared on modality switch, baseline reset to 0, startPresetView, setMode, and freshSession', () => {
    const orig = useSimStore.getState();
    const origHud = useHudStore.getState().hud;
    try {
      const prep = () => {
        useSimStore.getState().setMode('sandbox');
        useSimStore.getState().loadCase('hfref-severe-mr');
        useSimStore.getState().setModality('color');
        assert.equal(useSimStore.getState().preparePisa(null), true);
        assert.equal(useSimStore.getState().pisaPrepared, true);
      };

      // 1) Modality switch: color -> 2d -> color clears pisaPrepared
      prep();
      useSimStore.getState().setModality('2d');
      assert.equal(useSimStore.getState().pisaPrepared, false);
      useSimStore.getState().setModality('color');
      assert.equal(useSimStore.getState().pisaPrepared, false);

      // 2) Baseline reset to 0 via setColor clears pisaPrepared
      prep();
      useSimStore.getState().setColor({ baselineShiftMps: 0 });
      assert.equal(useSimStore.getState().pisaPrepared, false);

      // Non-zero baseline tweak keeps pisaPrepared intact
      prep();
      useSimStore.getState().setColor({ baselineShiftMps: 0.26 });
      assert.equal(useSimStore.getState().pisaPrepared, true);

      // 3) startPresetView clears pisaPrepared synchronously
      prep();
      void useSimStore.getState().startPresetView('plax');
      assert.equal(useSimStore.getState().pisaPrepared, false);

      // 4) setMode('guided') clears pisaPrepared
      prep();
      useSimStore.getState().setMode('guided');
      assert.equal(useSimStore.getState().pisaPrepared, false);

      // 5) loadCase (freshSession) clears pisaPrepared
      prep();
      useSimStore.getState().loadCase('normal-excellent-window');
      assert.equal(useSimStore.getState().pisaPrepared, false);
    } finally {
      useHudStore.getState().setHud(origHud);
      useSimStore.setState(orig, true);
    }
  });

  it('adjusts ONLY postprocess baselineShiftMps on frozen Color frames without altering acquired geometry', () => {
    const orig = useSimStore.getState();
    const origHud = useHudStore.getState().hud;
    try {
      useSimStore.getState().setMode('sandbox');
      useSimStore.getState().loadCase('mvp-primary-mr');
      useSimStore.getState().setModality('color');
      const narrowBox = {
        ...DEFAULT_COLOR,
        boxRMinCm: 5.5,
        boxRMaxCm: 10.2,
        boxThetaMinRad: -0.15,
        boxThetaMaxRad: 0.15,
        scaleMps: 0.66,
        baselineShiftMps: 0,
        invert: false,
      };
      useSimStore.setState({
        frozen: true,
        targetViewId: 'a4c',
        color: narrowBox,
        colorBoxCustom: true,
      });
      const st = useSimStore.getState();
      const hud = makeFrozenColorHud({
        phase: 0.22,
        scaleMps: 0.66,
        baselineShiftMps: 0,
        viewId: 'a4c',
        mitralNeck: { x: 300, y: 210, dx: 0, dy: 1 },
        caseId: st.caseId,
        sessionEpoch: st.sessionEpoch,
      });
      useHudStore.getState().setHud(hud);

      assert.equal(useSimStore.getState().preparePisa(hud), true);
      const next = useSimStore.getState();
      assert.equal(next.pisaPrepared, true);
      assert.equal(next.color.boxRMinCm, narrowBox.boxRMinCm);
      assert.equal(next.color.boxRMaxCm, narrowBox.boxRMaxCm);
      assert.equal(next.color.boxThetaMinRad, narrowBox.boxThetaMinRad);
      assert.equal(next.color.boxThetaMaxRad, narrowBox.boxThetaMaxRad);
      assert.equal(next.color.scaleMps, narrowBox.scaleMps);
      assert.equal(next.colorBoxCustom, true);
      assert.equal(next.color.baselineShiftMps, 0.28);

      const resolved = resolveFrozenColorSettings(hud.acquisition!.color, next.color);
      assert.ok(Math.abs(colorPisaAliasingVelocityMps(resolved) - 0.38) < 1e-6);

      // Frozen with invert=true mirrors shift to -0.28 so Va stays 0.38
      useSimStore.setState({ color: { ...next.color, invert: true, baselineShiftMps: 0 } });
      assert.equal(useSimStore.getState().preparePisa(hud), true);
      const nextInv = useSimStore.getState();
      assert.equal(nextInv.color.baselineShiftMps, -0.28);
      const resolvedInv = resolveFrozenColorSettings(hud.acquisition!.color, nextInv.color);
      assert.ok(Math.abs(colorPisaAliasingVelocityMps(resolvedInv) - 0.38) < 1e-6);
    } finally {
      useHudStore.getState().setHud(origHud);
      useSimStore.setState(orig, true);
    }
  });

  it('emits ZERO spurious PISA pills on passive baseline shifts (psax-av, subcostal-ivc, a4c, CMM->Color) and derives cues cleanly when armed or prepared', () => {
    const base = useSimStore.getInitialState();
    const colorState = {
      ...base,
      mode: 'sandbox' as const,
      examFinished: false,
      modality: 'color' as const,
      frozen: false,
      activeMeasurementId: null as string | null,
      pisaPrepared: false,
      phaseMarks: STANDARD_MARKS,
      color: { ...DEFAULT_COLOR, scaleMps: 0.68, baselineShiftMps: 0, invert: false },
      ui: { ...base.ui, reviewMode: false },
    };

    // 1) Default symmetric Color -> hidden
    assert.equal(derivePisaCue(colorState, null), null);

    // 2) Passive manual baseline shifts (+0.05 or +0.20) on psax-av, subcostal-ivc, or a4c without Preparar PISA / arming -> null!
    for (const viewId of ['psax-av', 'subcostal-ivc', 'a4c']) {
      const liveHud = {
        frozen: false,
        phase: 0.22,
        view: { bestViewId: viewId, score: 90 },
      } as unknown as SimOutput;
      for (const shift of [0.05, 0.2, 0.3, -0.2]) {
        assert.equal(
          derivePisaCue(
            { ...colorState, color: { ...colorState.color, baselineShiftMps: shift } },
            liveHud,
          ),
          null,
          `passive baselineShift=${shift} on ${viewId} must not emit spurious PISA pill`,
        );
      }
    }

    // 3) Live Color with mr-pisa-radius armed at Va=68 -> Va + Adjust button, no frozen phase hint
    const armedHigh = derivePisaCue({ ...colorState, activeMeasurementId: 'mr-pisa-radius' }, null)!;
    assert.equal(armedHigh.vaCmS, 68);
    assert.equal(armedHigh.vaOutOfRange, true);
    assert.equal(armedHigh.canAdjust, true);
    assert.equal(armedHigh.hint, null);

    // 4) Prepared PISA whose baseline was later over-shifted (Va=18 < 25) -> Adjust button offered
    const overShifted = derivePisaCue(
      {
        ...colorState,
        pisaPrepared: true,
        color: { ...colorState.color, baselineShiftMps: 0.5 },
      },
      null,
    )!;
    assert.equal(overShifted.vaCmS, 18);
    assert.equal(overShifted.vaOutOfRange, true);
    assert.equal(overShifted.canAdjust, true);

    // 5) Frozen diastolic frame with mr-pisa-radius armed -> systolic frame hint + Va adjust
    const diastolicHud = makeFrozenColorHud({
      phase: 0.72,
      scaleMps: 0.66,
      baselineShiftMps: 0,
      mitralNeck: null,
    });
    const diaCue = derivePisaCue(
      { ...colorState, frozen: true, activeMeasurementId: 'mr-pisa-radius' },
      diastolicHud,
    )!;
    assert.equal(diaCue.vaCmS, 66);
    assert.equal(diaCue.canAdjust, true);
    assert.equal(diaCue.hint, 'Selecciona un cuadro mesosistólico con convergencia visible');
    assert.equal(isSystolicPisaFrame(0.03, STANDARD_MARKS), false);
    assert.equal(isSystolicPisaFrame(0.22, STANDARD_MARKS), true);
    assert.equal(isSystolicPisaFrame(0.55, null), false);

    // 6) Frozen systolic frame with Va=38 and mitralNeck === null -> no mitral neck hint
    const noNeckHud = makeFrozenColorHud({
      phase: 0.22,
      scaleMps: 0.66,
      baselineShiftMps: 0,
      mitralNeck: null,
    });
    const noNeckCue = derivePisaCue(
      {
        ...colorState,
        frozen: true,
        activeMeasurementId: 'mr-pisa-radius',
        pisaPrepared: true,
        color: { ...colorState.color, baselineShiftMps: 0.28 },
      },
      noNeckHud,
    )!;
    assert.equal(noNeckCue.vaCmS, 38);
    assert.equal(noNeckCue.vaOutOfRange, false);
    assert.equal(noNeckCue.canAdjust, false);
    assert.equal(noNeckCue.hint, 'Sin cuello mitral visible en este cuadro');

    // 7) Frozen systolic frame with Va=38 and visible mitralNeck -> minimal Va badge only
    const readyHud = makeFrozenColorHud({
      phase: 0.22,
      scaleMps: 0.66,
      baselineShiftMps: 0,
      viewId: 'a4c',
      mitralNeck: { x: 300, y: 210, dx: 0, dy: 1 },
    });
    const readyCue = derivePisaCue(
      {
        ...colorState,
        frozen: true,
        activeMeasurementId: 'mr-pisa-radius',
        pisaPrepared: true,
        color: { ...colorState.color, baselineShiftMps: 0.28 },
      },
      readyHud,
    )!;
    assert.equal(readyCue.vaCmS, 38);
    assert.equal(readyCue.vaOutOfRange, false);
    assert.equal(readyCue.canAdjust, false);
    assert.equal(readyCue.hint, null);

    // 8) frozenPisaFeedbackKey stays empty live and distinguishes frozen modality, scaleMps, and viewId
    assert.equal(frozenPisaFeedbackKey({ ...readyHud, frozen: false }), '');
    assert.equal(frozenPisaFeedbackKey(readyHud), 'color:0.66:a4c');
    assert.notEqual(
      frozenPisaFeedbackKey(readyHud),
      frozenPisaFeedbackKey(makeFrozenColorHud({ phase: 0.22, scaleMps: 0.52, viewId: 'a4c' })),
    );
    assert.notEqual(
      frozenPisaFeedbackKey(readyHud),
      frozenPisaFeedbackKey(makeFrozenColorHud({ phase: 0.22, scaleMps: 0.66, viewId: 'plax' })),
    );

    // 9) Review mode suppresses PISA overlay
    assert.equal(
      derivePisaCue(
        {
          ...colorState,
          activeMeasurementId: 'mr-pisa-radius',
          pisaPrepared: true,
          ui: { ...colorState.ui, reviewMode: true },
        },
        readyHud,
      ),
      null,
    );
  });

  it('enforces blind exam privacy across preparePisa, DopplerTab, ColorBoxNotice, and FrozenMeasureStrip', () => {
    const orig = useSimStore.getState();
    const origHud = useHudStore.getState().hud;
    try {
      // 1) preparePisa is a strict no-op in active and finished exam modes
      useSimStore.getState().setMode('exam', 'hfref-severe-mr');
      useSimStore.getState().setModality('color');
      const beforeExamColor = { ...useSimStore.getState().color };
      assert.equal(useSimStore.getState().preparePisa(null), false);
      assert.equal(useSimStore.getState().pisaPrepared, false);
      assert.deepEqual(useSimStore.getState().color, beforeExamColor);

      useSimStore.setState({ examFinished: true });
      assert.equal(useSimStore.getState().preparePisa(null), false);
      assert.equal(useSimStore.getState().pisaPrepared, false);
      assert.deepEqual(useSimStore.getState().color, beforeExamColor);

      // 2) DopplerTab shows «Preparar PISA» in sandbox live Color on PISA-capable views, and hides it when frozen, on non-PISA views, or in exam
      staged<Sim>(
        useSimStore,
        { mode: 'sandbox', examFinished: false, modality: 'color', frozen: false, targetViewId: 'a4c', presetAnim: null },
        () => {
          const html = renderToStaticMarkup(createElement(DopplerTab));
          assert.match(html, /Preparar PISA/);
          assert.doesNotMatch(html, /<button[^>]*disabled=""[^>]*>Preparar PISA<\/button>/);
        },
      );
      staged<Sim>(
        useSimStore,
        { mode: 'sandbox', examFinished: false, modality: 'color', frozen: true, targetViewId: 'a4c', presetAnim: null },
        () => {
          const html = renderToStaticMarkup(createElement(DopplerTab));
          assert.doesNotMatch(html, /Preparar PISA/);
        },
      );
      staged<Sim>(
        useSimStore,
        { mode: 'sandbox', examFinished: false, modality: 'color', frozen: false, targetViewId: 'psax-av', presetAnim: null },
        () => {
          const html = renderToStaticMarkup(createElement(DopplerTab));
          assert.doesNotMatch(html, /Preparar PISA/);
        },
      );
      staged<Sim>(
        useSimStore,
        { mode: 'exam', examFinished: false, modality: 'color', frozen: false, targetViewId: 'a4c', presetAnim: null },
        () => {
          const html = renderToStaticMarkup(createElement(DopplerTab));
          assert.doesNotMatch(html, /Preparar PISA/);
        },
      );

      // 3) ColorBoxNotice in exam mode: hidden unless mr-pisa-radius armed; when armed shows ONLY neutral Va readout
      const diaNoNeckHud = makeFrozenColorHud({
        phase: 0.72,
        scaleMps: 0.66,
        baselineShiftMps: 0,
        viewId: 'a4c',
        mitralNeck: null,
      });
      staged<Sim>(
        useSimStore,
        {
          mode: 'exam',
          examFinished: false,
          modality: 'color',
          frozen: true,
          activeMeasurementId: null,
          pisaPrepared: false,
          color: { ...DEFAULT_COLOR, scaleMps: 0.66, baselineShiftMps: 0.28 },
        },
        () => {
          staged<HudState>(useHudStore, { hud: diaNoNeckHud }, () => {
            assert.equal(renderToStaticMarkup(createElement(ColorBoxNotice)), '');
          });
        },
      );
      staged<Sim>(
        useSimStore,
        {
          mode: 'exam',
          examFinished: false,
          modality: 'color',
          frozen: true,
          activeMeasurementId: 'mr-pisa-radius',
          pisaPrepared: false,
          color: { ...DEFAULT_COLOR, scaleMps: 0.66, baselineShiftMps: 0 },
        },
        () => {
          staged<HudState>(useHudStore, { hud: diaNoNeckHud }, () => {
            const html = renderToStaticMarkup(createElement(ColorBoxNotice));
            assert.match(html, /PISA · Va 66 cm\/s/);
            assert.doesNotMatch(html, /Ajustar Va/);
            assert.doesNotMatch(html, /mesosistólico|cuello mitral/i);
            assert.doesNotMatch(html, /pisa-notice-va warn/);
          });
        },
      );

      // 4) ColorBoxNotice in sandbox shows Va + Ajustar Va + diastolic hint on frozen unshifted diastole
      staged<Sim>(
        useSimStore,
        {
          mode: 'sandbox',
          examFinished: false,
          modality: 'color',
          frozen: true,
          activeMeasurementId: 'mr-pisa-radius',
          pisaPrepared: false,
          color: { ...DEFAULT_COLOR, scaleMps: 0.66, baselineShiftMps: 0 },
        },
        () => {
          staged<HudState>(useHudStore, { hud: diaNoNeckHud }, () => {
            const html = renderToStaticMarkup(createElement(ColorBoxNotice));
            assert.match(html, /PISA · Va 66 cm\/s/);
            assert.match(html, /Ajustar Va \(~38 cm\/s\)/);
            assert.match(html, /Selecciona un cuadro mesosistólico con convergencia visible/);
          });
        },
      );

      // 5) FrozenMeasureStrip: offers Preparar PISA on systolic unshifted Color, hides it once Va ≈ 38 or in diastole/exam
      const sysHud = makeFrozenColorHud({
        phase: 0.22,
        scaleMps: 0.66,
        baselineShiftMps: 0,
        viewId: 'a4c',
        mitralNeck: { x: 300, y: 210, dx: 0, dy: 1 },
      });
      useHudStore.getState().setHud(sysHud);
      staged<Sim>(
        useSimStore,
        {
          mode: 'sandbox',
          examFinished: false,
          modality: 'color',
          frozen: true,
          activeTool: 'none',
          caseId: 'hfref-severe-mr',
          measurements: [],
          color: { ...DEFAULT_COLOR, scaleMps: 0.66, baselineShiftMps: 0 },
        },
        () => {
          staged<HudState>(useHudStore, { hud: sysHud }, () => {
            const html = renderToStaticMarkup(createElement(FrozenMeasureStrip));
            assert.match(html, /PISA IM/);
            assert.match(html, /Preparar PISA/);
            assert.doesNotMatch(html, /is-off-phase/);
          });
        },
      );
      staged<Sim>(
        useSimStore,
        {
          mode: 'sandbox',
          examFinished: false,
          modality: 'color',
          frozen: true,
          activeTool: 'none',
          caseId: 'hfref-severe-mr',
          measurements: [],
          color: { ...DEFAULT_COLOR, scaleMps: 0.66, baselineShiftMps: 0.28 },
        },
        () => {
          staged<HudState>(useHudStore, { hud: sysHud }, () => {
            const html = renderToStaticMarkup(createElement(FrozenMeasureStrip));
            assert.match(html, /PISA IM/);
            assert.doesNotMatch(html, /Preparar PISA/);
            assert.match(html, /Va 38 cm\/s/);
          });
        },
      );
      useHudStore.getState().setHud(diaNoNeckHud);
      staged<Sim>(
        useSimStore,
        {
          mode: 'sandbox',
          examFinished: false,
          modality: 'color',
          frozen: true,
          activeTool: 'none',
          caseId: 'hfref-severe-mr',
          measurements: [],
          color: { ...DEFAULT_COLOR, scaleMps: 0.66, baselineShiftMps: 0 },
        },
        () => {
          staged<HudState>(useHudStore, { hud: diaNoNeckHud }, () => {
            const html = renderToStaticMarkup(createElement(FrozenMeasureStrip));
            assert.match(html, /is-off-phase/);
            assert.match(html, /Selecciona un cuadro mesosistólico/);
            assert.doesNotMatch(html, /Preparar PISA/);
          });
        },
      );
      staged<Sim>(
        useSimStore,
        {
          mode: 'exam',
          examFinished: false,
          modality: 'color',
          frozen: true,
          activeTool: 'none',
          measurements: [],
        },
        () => {
          staged<HudState>(useHudStore, { hud: sysHud }, () => {
            assert.equal(renderToStaticMarkup(createElement(FrozenMeasureStrip)), '');
          });
        },
      );
    } finally {
      useHudStore.getState().setHud(origHud);
      useSimStore.setState(orig, true);
    }
  });
});
