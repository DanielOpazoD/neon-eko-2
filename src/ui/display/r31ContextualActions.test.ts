import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { frameBus } from '@/app/frameBus';
import { useHudStore, useSimStore } from '@/app/store';
import { Structure } from '@/simulator/anatomy/tissue';
import type { FrameAcquisition, PhaseMarks, SimOutput } from '@/simulator/core/protocol';
import { DEFAULT_COLOR } from '@/simulator/doppler/color/colorDoppler';
import type { Measurement } from '@/simulator/measurements/types';
import { ChamberPhaseBar } from '../ChamberPhaseBar';
import { DopplerTab, showsDopplerTabPreparePisa } from '../console/DopplerTab';
import { contextualSpecs, frozenImageSpecs } from '../console/measureContext';
import {
  MeasureTab,
  OK_NOTICE_MS,
  OneClickAutoHub,
  viewSuggestedAutoActions,
} from '../console/MeasureTab';
import {
  cancelGuidedAutoMeasure,
  runGuidedAutoMeasure,
  type OrchestratorDeps,
} from './autoMeasureOrchestrator';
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

const SECTOR = {
  width: 640,
  height: 480,
  apexX: 320,
  apexY: 16,
  pxPerCm: 24,
  depthCm: 18,
  sectorRad: (80 * Math.PI) / 180,
  invertLR: false,
};

const CW_STRIP = {
  kind: 'spectral' as const,
  x: 0,
  y: 260,
  width: 640,
  height: 220,
  columns: 640,
  headColumn: 400,
  headTimeS: 10,
  secondsPerColumn: 2 / 640,
  topValue: 1.0,
  bottomValue: -5.5,
  acquisitionId: 9,
};

function makeFrozenColorHud(opts: {
  viewId: string;
  phase: number;
  mitralNeck?: SimOutput['mitralNeck'];
  aorticNeck?: SimOutput['aorticNeck'];
  scaleMps?: number;
  baselineShiftMps?: number;
  caseId?: string;
  sessionEpoch?: number;
}): SimOutput {
  return {
    frozen: true,
    frameId: 42,
    phase: opts.phase,
    timeS: 2.2,
    beatIndex: 2,
    rrS: 0.85,
    cineLength: 1,
    cineWindow: { startS: 1.5, endS: 2.5, frameS: 2.2 },
    mitralNeck: opts.mitralNeck,
    aorticNeck: opts.aorticNeck,
    sector: SECTOR,
    strip: {
      kind: null,
      x: 0,
      y: 480,
      width: 640,
      height: 0,
      columns: 0,
      headColumn: 0,
      topValue: 0,
      bottomValue: 0,
      secondsPerColumn: 0.005,
    },
    view: { bestViewId: opts.viewId, score: 92, components: { gain: 0.9 } },
    gate: null,
    acquisition: {
      modality: 'color',
      caseId: opts.caseId ?? 'hfref-severe-mr',
      sessionEpoch: opts.sessionEpoch ?? 1,
      color: {
        ...DEFAULT_COLOR,
        scaleMps: opts.scaleMps ?? 0.66,
        baselineShiftMps: opts.baselineShiftMps ?? 0,
        invert: false,
      },
      phaseMarks: STANDARD_MARKS,
    },
  } as unknown as SimOutput;
}

function makeFrozenCwHud(opts: {
  viewId: string;
  gate: SimOutput['gate'];
  caseId?: string;
  strip?: Partial<typeof CW_STRIP>;
}): SimOutput {
  const strip = opts.strip ? { ...CW_STRIP, ...opts.strip } : CW_STRIP;
  return {
    frozen: true,
    frameId: 50,
    phase: 0.25,
    timeS: 10,
    beatIndex: 4,
    rrS: 0.88,
    cineLength: 1,
    cineWindow: { startS: 8, endS: 10, frameS: 10 },
    sector: SECTOR,
    strip,
    view: { bestViewId: opts.viewId, score: 91, components: { gain: 0.9 } },
    gate: opts.gate,
    acquisition: {
      modality: 'cw',
      caseId: opts.caseId ?? 'aortic-stenosis-severe',
      sessionEpoch: 1,
      stripAcquisitionId: strip.acquisitionId,
      phaseMarks: STANDARD_MARKS,
    },
  } as unknown as SimOutput;
}

function takenCw(measurementId: string, caseId = 'aortic-stenosis-severe'): Measurement {
  return {
    id: `${measurementId}-cw`,
    kind: measurementId.includes('vti') ? 'vti' : 'velocity',
    measurementId,
    technique: null,
    label: measurementId,
    value: 4.4,
    units: measurementId.includes('vti') ? 'cm' : 'm/s',
    modality: 'cw',
    sourceViewId: 'a5c',
    viewScore: 91,
    frameId: 50,
    phase: 0.25,
    timeS: 9.2,
    geometry: [{ x: 200, y: 400 }],
    captureStrip: CW_STRIP,
    acquisition: {
      caseId,
      sessionEpoch: 1,
      modality: 'cw',
    } as unknown as FrameAcquisition,
    imageQualityScore: 90,
    userAssisted: true,
    referenceGuidelineIds: [],
    createdAt: '2026-01-01T00:00:00Z',
  };
}

function makeSimpsonPair(view: 'a4c' | 'a2c', edvMl: number, esvMl: number, frameBase: number): Measurement[] {
  const contour = [
    { x: 160, y: 200 },
    { x: 150, y: 150 },
    { x: 160, y: 100 },
    { x: 190, y: 60 },
    { x: 220, y: 100 },
    { x: 230, y: 150 },
    { x: 220, y: 200 },
  ];
  const acq = {
    caseId: 'hfref-severe-mr',
    sessionEpoch: 1,
    anatomy: 'analytic',
    modality: '2d',
  } as unknown as FrameAcquisition;
  return [
    {
      id: `ed-${view}`,
      kind: 'volume',
      measurementId: 'lv-edv-simpson',
      technique: null,
      label: 'Volumen telediastólico del VI (Simpson)',
      value: edvMl,
      units: 'mL',
      modality: '2d',
      sourceViewId: view,
      viewScore: 93,
      frameId: frameBase,
      phase: 0,
      timeS: 1.0,
      geometry: contour,
      captureSector: { ...SECTOR, pxPerCm: 20 },
      acquisition: acq,
      derived: { longAxisCm: 7.0 },
      imageQualityScore: 90,
      userAssisted: true,
      referenceGuidelineIds: [],
      createdAt: '2026-01-01T00:00:01Z',
    },
    {
      id: `es-${view}`,
      kind: 'volume',
      measurementId: 'lv-esv-simpson',
      technique: null,
      label: 'Volumen telesistólico del VI (Simpson)',
      value: esvMl,
      units: 'mL',
      modality: '2d',
      sourceViewId: view,
      viewScore: 93,
      frameId: frameBase + 10,
      phase: 0.4,
      timeS: 1.35,
      // Fixed long axis. Disc volumes scale with the square of the diameter.
      geometry: contour.map(({ x, y }) => ({ x: 190 + (x - 190) * Math.sqrt(esvMl / edvMl), y })),
      captureSector: { ...SECTOR, pxPerCm: 20 },
      acquisition: acq,
      derived: { longAxisCm: 7.0 },
      imageQualityScore: 90,
      userAssisted: true,
      referenceGuidelineIds: [],
      createdAt: '2026-01-01T00:00:02Z',
    },
  ];
}

describe('R31.4 — Clinically congruent frozen quick-measure suggestions', () => {
  it('Capture 04: surfaces PISA IM and VC IM first on A4C Color MR with pisaPrepared or systolic mitralNeck (never Área AD first)', () => {
    const sysMrHud = makeFrozenColorHud({
      viewId: 'a4c',
      phase: 0.22,
      mitralNeck: { x: 300, y: 210, dx: 0, dy: 1 },
      aorticNeck: null,
      caseId: 'hfref-severe-mr',
    });

    // With systolic mitralNeck (before Preparar PISA)
    const withNeck = frozenImageSpecs([], sysMrHud, true, ['lv-edv-simpson', 'mitral-e'], {
      pisaPrepared: false,
    });
    assert.deepEqual(
      withNeck.map((s) => s.id),
      ['mr-pisa-radius', 'mr-vena-contracta'],
    );
    assert.ok(withNeck.length <= 3);

    // With pisaPrepared = true
    const prepared = frozenImageSpecs([], sysMrHud, true, [], { pisaPrepared: true });
    assert.deepEqual(
      prepared.map((s) => s.id),
      ['mr-pisa-radius', 'mr-vena-contracta'],
    );

    // Even neutral A4C Color (without neck/pisaPrepared) keeps Color regurgitant specs ahead of Área AD
    const neutralA4c = contextualSpecs('a4c', 'color', []);
    assert.ok(neutralA4c.length <= 3);
    assert.notEqual(neutralA4c[0]?.id, 'ra-area', 'Área AD must not appear first on A4C Color');
    const idxRa = neutralA4c.findIndex((s) => s.id === 'ra-area');
    const idxPisa = neutralA4c.findIndex((s) => s.id === 'mr-pisa-radius');
    const idxVc = neutralA4c.findIndex((s) => s.id === 'mr-vena-contracta');
    assert.ok(idxVc >= 0 && idxPisa >= 0 && (idxRa === -1 || (idxVc < idxRa && idxPisa < idxRa)));

    // Rendered FrozenMeasureStrip on A4C Color MR shows PISA IM then VC IM (no Área AD clutter)
    const origHud = useHudStore.getState().hud;
    try {
      useHudStore.getState().setHud(sysMrHud);
      staged<Sim>(
        useSimStore,
        {
          mode: 'sandbox',
          examFinished: false,
          modality: 'color',
          frozen: true,
          activeTool: 'none',
          caseId: 'hfref-severe-mr',
          pisaPrepared: true,
          measurements: [],
          color: { ...DEFAULT_COLOR, scaleMps: 0.66, baselineShiftMps: 0.28 },
        },
        () => {
          staged<HudState>(useHudStore, { hud: sysMrHud }, () => {
            const html = renderToStaticMarkup(createElement(FrozenMeasureStrip));
            const pisaPos = html.indexOf('PISA IM');
            const vcPos = html.indexOf('VC IM');
            assert.ok(pisaPos >= 0 && vcPos > pisaPos, 'PISA IM must precede VC IM');
            assert.doesNotMatch(html, /Área AD/);
            assert.doesNotMatch(html, /Preparar PISA/);
          });
        },
      );
    } finally {
      useHudStore.getState().setHud(origHud);
    }
  });

  it('Capture 05: surfaces VC IAo and PISA IAo on diastolic PLAX Color AR with aorticNeck and no mitralNeck (zero VC IM / PISA IM / Preparar PISA)', () => {
    const diaArHud = makeFrozenColorHud({
      viewId: 'plax',
      phase: 0.54,
      aorticNeck: { x: 290, y: 175, dx: -0.6, dy: 0.8 },
      mitralNeck: null,
      caseId: 'aortic-regurgitation-severe',
    });

    const specs = frozenImageSpecs([], diaArHud, true, ['lv-edd', 'ar-vmax', 'ar-pht', 'ar-vena-contracta']);
    assert.deepEqual(
      specs.map((s) => s.id),
      ['ar-vena-contracta', 'ar-pisa-radius'],
      'diastolic AR PLAX must offer VC and PISA IAo without padding with mitral specs',
    );

    // Even when requiredIds is empty (e.g. generic sandbox check), aorticNeck + diastole still isolates aortic measures
    const specsNoReq = frozenImageSpecs([], diaArHud, true, []);
    assert.deepEqual(
      specsNoReq.map((s) => s.id),
      ['ar-vena-contracta', 'ar-pisa-radius'],
    );

    // At the ejectionEnd boundary (0.38, where systole and diastole windows overlap), single-neck frames stay congruent
    const boundaryAr = frozenImageSpecs(
      [],
      makeFrozenColorHud({
        viewId: 'plax',
        phase: 0.38,
        aorticNeck: { x: 290, y: 175, dx: -0.6, dy: 0.8 },
        mitralNeck: null,
        caseId: 'aortic-regurgitation-severe',
      }),
      true,
      [],
    );
    assert.deepEqual(
      boundaryAr.map((s) => s.id),
      ['ar-vena-contracta', 'ar-pisa-radius'],
    );
    const boundaryMr = frozenImageSpecs(
      [],
      makeFrozenColorHud({
        viewId: 'plax',
        phase: 0.38,
        mitralNeck: { x: 300, y: 210, dx: 0, dy: 1 },
        aorticNeck: null,
        caseId: 'mvp-primary-mr',
      }),
      true,
      [],
    );
    assert.deepEqual(
      boundaryMr.map((s) => s.id),
      ['mr-pisa-radius', 'mr-vena-contracta'],
    );

    // FrozenMeasureStrip renders VC and PISA IAo, and neither FrozenMeasureStrip nor DopplerTab renders Preparar PISA
    const origHud = useHudStore.getState().hud;
    try {
      useHudStore.getState().setHud(diaArHud);
      staged<Sim>(
        useSimStore,
        {
          mode: 'sandbox',
          examFinished: false,
          modality: 'color',
          frozen: true,
          activeTool: 'none',
          caseId: 'aortic-regurgitation-severe',
          targetViewId: 'plax',
          pisaPrepared: false,
          measurements: [],
          color: { ...DEFAULT_COLOR, scaleMps: 0.66, baselineShiftMps: 0 },
        },
        () => {
          staged<HudState>(useHudStore, { hud: diaArHud }, () => {
            const stripHtml = renderToStaticMarkup(createElement(FrozenMeasureStrip));
            const dopplerHtml = renderToStaticMarkup(createElement(DopplerTab));
            assert.match(stripHtml, /VC IAo/);
            assert.match(stripHtml, /PISA IAo/);
            assert.match(stripHtml, /Va IAo ~38/);
            assert.doesNotMatch(stripHtml, /VC IM|PISA IM|Preparar PISA/);
            assert.doesNotMatch(dopplerHtml, /Preparar PISA/);
          });
        },
      );
    } finally {
      useHudStore.getState().setHud(origHud);
    }
  });

  it('Capture 06: caps frozen CW suggestions to max 3 without padding and excludes incompatible AR/MR targets on aortic AS CW', () => {
    const aorticAsGate: NonNullable<SimOutput['gate']> = {
      thetaRad: 0.04,
      depthCm: 9,
      structure: Structure.AorticValve,
      tissue: 1,
      flowPresent: true,
      flowAngleDeg: 18,
      phaseAngleDeg: { systole: 18, diastole: null },
      cwMitralCoreMps: 0,
      lineStructures: [
        Structure.LvApex,
        Structure.LvCavity,
        Structure.Lvot,
        Structure.AorticValve,
        Structure.AorticRoot,
        Structure.AscendingAorta,
      ],
    };

    for (const viewId of ['a5c', 'a3c'] as const) {
      const asHud = makeFrozenCwHud({ viewId, gate: aorticAsGate, caseId: 'aortic-stenosis-severe' });
      const alreadyMeasured = [takenCw('av-vti'), takenCw('av-vmax')];

      const pending = frozenImageSpecs(alreadyMeasured, asHud, true, ['lvot-vti', 'av-vti', 'av-vmax']);
      assert.ok(pending.length <= 3, `${viewId}: must cap at 3`);
      assert.deepEqual(
        pending.map((s) => s.id),
        ['lvot-peak-velocity'],
        `${viewId}: must NOT pad with Vmax IAo, PHT IAo, or Vmax IM when only systolic outflow CW is present`,
      );
      for (const bad of ['ar-vmax', 'ar-pht', 'mr-vmax', 'mr-vti', 'mitral-vti', 'mitral-pht']) {
        assert.equal(
          pending.some((s) => s.id === bad),
          false,
          `${viewId}: ${bad} must be excluded on systolic aortic AS CW`,
        );
      }

      // Even on HOCM A3C where the aortic ray grazes MitralAnterior without entering LaCavity, MR/mitral stay excluded
      const hocmGate: NonNullable<SimOutput['gate']> = {
        ...aorticAsGate,
        lineStructures: [...aorticAsGate.lineStructures, Structure.MitralAnterior],
      };
      const hocmSpecs = frozenImageSpecs(
        [takenCw('av-vti', 'hocm-sam'), takenCw('av-vmax', 'hocm-sam')],
        makeFrozenCwHud({ viewId, gate: hocmGate, caseId: 'hocm-sam' }),
        true,
        ['lvot-peak-velocity'],
      );
      assert.deepEqual(
        hocmSpecs.map((s) => s.id),
        ['lvot-peak-velocity'],
      );
    }

    // Conversely, an A3C CW diastolic AR jet offers its peak, PHT and regurgitant VTI
    const arGate: NonNullable<SimOutput['gate']> = {
      ...aorticAsGate,
      phaseAngleDeg: { systole: 24, diastole: 22 },
    };
    const arSpecs = frozenImageSpecs(
      [],
      makeFrozenCwHud({
        viewId: 'a3c',
        gate: arGate,
        caseId: 'aortic-regurgitation-severe',
        strip: { topValue: 5.0, bottomValue: -0.6 },
      }),
      true,
      ['ar-vmax', 'ar-pht'],
    );
    assert.ok(arSpecs.length <= 3);
    assert.deepEqual(
      arSpecs.map((s) => s.id),
      ['ar-vmax', 'ar-pht', 'ar-vti'],
    );
    assert.equal(arSpecs.some((s) => s.id === 'mr-vmax'), false);

    // Pure mitral ray on A3C CW excludes aortic targets
    const mitralRayGate: NonNullable<SimOutput['gate']> = {
      thetaRad: -0.1,
      depthCm: 9,
      structure: Structure.MitralAnterior,
      tissue: 1,
      flowPresent: true,
      flowAngleDeg: 12,
      phaseAngleDeg: { systole: 16, diastole: 10 },
      cwMitralCoreMps: 1.4,
      lineStructures: [Structure.LvApex, Structure.LvCavity, Structure.MitralAnterior, Structure.LaCavity],
    };
    const mitralSpecs = frozenImageSpecs(
      [],
      makeFrozenCwHud({ viewId: 'a3c', gate: mitralRayGate, caseId: 'mvp-primary-mr' }),
      true,
    );
    assert.ok(mitralSpecs.length <= 3);
    assert.equal(mitralSpecs.some((s) => s.id === 'av-vti' || s.id === 'ar-vmax'), false);
    assert.ok(mitralSpecs.some((s) => s.id === 'mr-vmax'));
  });
});

describe('R31.4 — Zero duplicate «Preparar PISA» triggers across DopplerTab & FrozenMeasureStrip', () => {
  it('keeps DopplerTab live-only on PISA-capable views and FrozenMeasureStrip frozen-only with systolic mitral neck support', () => {
    // Pure helper contract
    for (const v of ['a4c', 'a3c', 'a2c', 'plax', 'a5c', 'psax-av', 'rv-focused', 'subcostal-4c']) {
      assert.equal(showsDopplerTabPreparePisa({ mode: 'sandbox', modality: 'color', frozen: false, viewId: v }), true);
      assert.equal(showsDopplerTabPreparePisa({ mode: 'guided', modality: 'color', frozen: false, viewId: v }), true);
      assert.equal(showsDopplerTabPreparePisa({ mode: 'sandbox', modality: 'color', frozen: true, viewId: v }), false);
      assert.equal(showsDopplerTabPreparePisa({ mode: 'exam', modality: 'color', frozen: false, viewId: v }), false);
    }
    for (const nonPisa of ['psax-pm', 'subcostal-ivc', null]) {
      assert.equal(
        showsDopplerTabPreparePisa({ mode: 'sandbox', modality: 'color', frozen: false, viewId: nonPisa }),
        false,
        `view=${String(nonPisa)} must not show Preparar PISA`,
      );
    }

    const origHud = useHudStore.getState().hud;
    try {
      const countPreparePisa = () => {
        const d = renderToStaticMarkup(createElement(DopplerTab));
        const f = renderToStaticMarkup(createElement(FrozenMeasureStrip));
        return (
          (d.match(/<button[^>]*>Preparar PISA<\/button>/g)?.length ?? 0) +
          (f.match(/<button[^>]*>Preparar PISA<\/button>/g)?.length ?? 0)
        );
      };

      // 1) Live PLAX Color -> ONLY DopplerTab shows Preparar PISA (total = 1)
      const livePlaxHud = {
        frozen: false,
        view: { bestViewId: 'plax', score: 92 },
        acquisition: { modality: 'color' },
      } as unknown as SimOutput;
      useHudStore.getState().setHud(livePlaxHud);
      staged<Sim>(
        useSimStore,
        {
          mode: 'sandbox',
          examFinished: false,
          modality: 'color',
          frozen: false,
          activeTool: 'none',
          targetViewId: 'plax',
          presetAnim: null,
          pisaPrepared: false,
          color: { ...DEFAULT_COLOR, scaleMps: 0.66, baselineShiftMps: 0 },
        },
        () => {
          staged<HudState>(useHudStore, { hud: livePlaxHud }, () => {
            assert.equal(countPreparePisa(), 1);
            assert.match(renderToStaticMarkup(createElement(DopplerTab)), /Preparar PISA/);
            assert.equal(renderToStaticMarkup(createElement(FrozenMeasureStrip)), '');
          });
        },
      );

      // 2) Frozen PLAX Color systolic MR (mitralNeck present, Va=66, !pisaPrepared) -> ONLY FrozenMeasureStrip shows it (total = 1)
      const frozenSysMrPlax = makeFrozenColorHud({
        viewId: 'plax',
        phase: 0.22,
        mitralNeck: { x: 300, y: 210, dx: 0, dy: 1 },
        aorticNeck: null,
        caseId: 'mvp-primary-mr',
      });
      useHudStore.getState().setHud(frozenSysMrPlax);
      staged<Sim>(
        useSimStore,
        {
          mode: 'sandbox',
          examFinished: false,
          modality: 'color',
          frozen: true,
          activeTool: 'none',
          targetViewId: 'plax',
          caseId: 'mvp-primary-mr',
          pisaPrepared: false,
          measurements: [],
          color: { ...DEFAULT_COLOR, scaleMps: 0.66, baselineShiftMps: 0 },
        },
        () => {
          staged<HudState>(useHudStore, { hud: frozenSysMrPlax }, () => {
            assert.equal(countPreparePisa(), 1);
            assert.doesNotMatch(renderToStaticMarkup(createElement(DopplerTab)), /Preparar PISA/);
            assert.match(renderToStaticMarkup(createElement(FrozenMeasureStrip)), /Preparar PISA/);
          });
        },
      );

      // 3) Same frozen frame when already pisaPrepared -> total = 0
      staged<Sim>(
        useSimStore,
        {
          mode: 'sandbox',
          examFinished: false,
          modality: 'color',
          frozen: true,
          activeTool: 'none',
          targetViewId: 'plax',
          caseId: 'mvp-primary-mr',
          pisaPrepared: true,
          measurements: [],
          color: { ...DEFAULT_COLOR, scaleMps: 0.66, baselineShiftMps: 0.28 },
        },
        () => {
          staged<HudState>(useHudStore, { hud: frozenSysMrPlax }, () => {
            assert.equal(countPreparePisa(), 0);
          });
        },
      );

      // 4) Frozen systolic A4C Color with mitralNeck === null (off-plane commissural neck with visible MR PISA) & Va=66 -> ONLY FrozenMeasureStrip shows Preparar PISA (total = 1)
      const frozenOffPlaneMrA4c = makeFrozenColorHud({
        viewId: 'a4c',
        phase: 0.22,
        mitralNeck: null,
        aorticNeck: null,
        caseId: 'hfref-severe-mr',
      });
      useHudStore.getState().setHud(frozenOffPlaneMrA4c);
      staged<Sim>(
        useSimStore,
        {
          mode: 'sandbox',
          examFinished: false,
          modality: 'color',
          frozen: true,
          activeTool: 'none',
          targetViewId: 'a4c',
          caseId: 'hfref-severe-mr',
          pisaPrepared: false,
          measurements: [],
          color: { ...DEFAULT_COLOR, scaleMps: 0.66, baselineShiftMps: 0 },
        },
        () => {
          staged<HudState>(useHudStore, { hud: frozenOffPlaneMrA4c }, () => {
            assert.equal(countPreparePisa(), 1);
            assert.doesNotMatch(renderToStaticMarkup(createElement(DopplerTab)), /Preparar PISA/);
            assert.match(renderToStaticMarkup(createElement(FrozenMeasureStrip)), /Preparar PISA/);
          });
        },
      );

      // 5) Frozen diastolic AR offers only the aortic Va adjustment, without a mitral trigger.
      const frozenDiaArPlax = makeFrozenColorHud({
        viewId: 'plax',
        phase: 0.54,
        mitralNeck: null,
        aorticNeck: { x: 290, y: 175, dx: -0.6, dy: 0.8 },
        caseId: 'aortic-regurgitation-severe',
      });
      useHudStore.getState().setHud(frozenDiaArPlax);
      staged<Sim>(
        useSimStore,
        {
          mode: 'sandbox',
          examFinished: false,
          modality: 'color',
          frozen: true,
          activeTool: 'none',
          targetViewId: 'plax',
          caseId: 'aortic-regurgitation-severe',
          pisaPrepared: false,
          measurements: [],
          color: { ...DEFAULT_COLOR, scaleMps: 0.66, baselineShiftMps: 0 },
        },
        () => {
          staged<HudState>(useHudStore, { hud: frozenDiaArPlax }, () => {
            assert.equal(countPreparePisa(), 0);
            assert.match(renderToStaticMarkup(createElement(FrozenMeasureStrip)), /Va IAo ~38/);
          });
        },
      );
    } finally {
      useHudStore.getState().setHud(origHud);
    }
  });
});

describe('R31.4 — Pure modality-coherent «En [Vista]» row & Simpson FEVI deduplication', () => {
  const renderHub = (over: Partial<Parameters<typeof OneClickAutoHub>[0]> = {}) =>
    renderToStaticMarkup(
      createElement(OneClickAutoHub, {
        measurements: [],
        modality: '2d',
        currentViewId: 'a4c',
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

  it('keeps TDI / PW / CW / M-mode «En [Vista]» rows strictly modality-pure with zero 2D padding', () => {
    // TDI on A4C: ONLY e′ septal & e′ lateral
    assert.deepEqual(viewSuggestedAutoActions('a4c', 'tdi'), ['tdi-septal', 'tdi-lateral']);
    const tdiHtml = renderHub({ currentViewId: 'a4c', modality: 'tdi' });
    const suggestBlock = /data-testid="view-suggested-measures"[\s\S]*?<\/div><\/div>/.exec(tdiHtml)?.[0] ?? '';
    assert.match(suggestBlock, /En A4C/);
    assert.match(suggestBlock, /e′ septal/);
    assert.match(suggestBlock, /e′ lateral/);
    assert.doesNotMatch(suggestBlock, /FEVI A4C|AI A4C|>2D</);

    // PW on A4C & A5C: ONLY PW actions
    assert.deepEqual(viewSuggestedAutoActions('a4c', 'pw'), ['mitral-ea']);
    assert.deepEqual(viewSuggestedAutoActions('a5c', 'pw'), ['lvot-vti']);
    assert.deepEqual(viewSuggestedAutoActions('a3c', 'pw'), ['lvot-vti']);

    // CW on A5C, A4C, RV-focused: ONLY CW actions
    assert.deepEqual(viewSuggestedAutoActions('a5c', 'cw'), ['av-vti', 'ar-pht', 'lvot-peak-velocity']);
    assert.deepEqual(viewSuggestedAutoActions('a4c', 'cw'), ['mitral-mean-gradient']);
    assert.deepEqual(viewSuggestedAutoActions('rv-focused', 'cw'), ['tr-vmax']);

    // M-mode on A4C & RV-focused: ONLY TAPSE; PLAX in TDI/PW/CW/M-mode hides the 2D shortcut cleanly
    assert.deepEqual(viewSuggestedAutoActions('a4c', 'm-mode'), ['tapse']);
    assert.deepEqual(viewSuggestedAutoActions('rv-focused', 'm-mode'), ['tapse']);
    assert.deepEqual(viewSuggestedAutoActions('plax', 'tdi'), []);
    assert.deepEqual(viewSuggestedAutoActions('a4c', 'cmm'), []);

    // 2D / Color still keep view-relevant shortcuts (max 4)
    const a4c2d = viewSuggestedAutoActions('a4c', '2d');
    assert.ok(a4c2d.length <= 4 && a4c2d[0] === 'lv-a4c' && a4c2d[1] === 'la-a4c');
    assert.deepEqual(viewSuggestedAutoActions('plax', '2d'), ['plax-all']);
  });

  it('Capture 12: reduces duplicate monoplane Simpson FEVI readouts down to header KPI + on-image bar while keeping TD, TS, and Completar Simpson con A2C', () => {
    assert.equal(OK_NOTICE_MS, 4500);
    // 245 mL EDV, 186 mL ESV => EF = 59/245 = 24.08% -> "24%"
    const a4cPair = makeSimpsonPair('a4c', 245, 186, 10);
    const acq = a4cPair[0]!.acquisition!;

    const hubHtml = renderHub({
      measurements: a4cPair,
      modality: '2d',
      currentViewId: 'a4c',
      displayedFrameId: 10,
      cineWindow: { startS: 0.5, endS: 2.0 },
      hudAcquisition: acq,
    });

    // Exactly ONE "24%" readout inside OneClickAutoHub (the group header KPI "FEVI A4C 24%")
    const hubPctMatches = hubHtml.match(/24%/g) ?? [];
    assert.equal(
      hubPctMatches.length,
      1,
      `expected 24% once in OneClickAutoHub (header KPI only), got ${hubPctMatches.length}`,
    );
    assert.match(hubHtml, /<span class="auto-group-kpi">FEVI A4C 24%<\/span>/);
    // En A4C chip shows clean checkmark without repeating 24%
    assert.match(
      hubHtml,
      /class="ghost auto-view-chip done"[^>]*><span>FEVI A4C<\/span><span class="auto-tile-val">✓<\/span>/,
    );
    // Inner Simpson · A4C button shows clean checkmark without repeating 24%
    assert.match(
      hubHtml,
      /data-auto-action="lv-a4c"[^>]*><span class="auto-tile-name">Simpson · A4C<\/span><span class="auto-tile-val">✓<\/span>/,
    );
    // TD, TS, and Completar Simpson con A2C stay fully intact
    assert.match(hubHtml, /TD · 245 mL/);
    assert.match(hubHtml, /TS · 186 mL/);
    assert.match(hubHtml, /Completar Simpson con A2C/);

    // Combined with the on-image ChamberPhaseBar ("SIMPSON A4C" · "FEVI 24%"), total on screen is 2
    const origHud = useHudStore.getState().hud;
    try {
      const frozen2dHud = {
        frozen: true,
        frameId: 10,
        cineLength: 30,
        cineWindow: { startS: 0.5, endS: 2.0, frameS: 1.0 },
        view: { bestViewId: 'a4c', score: 93 },
        acquisition: acq,
      } as unknown as SimOutput;
      useHudStore.getState().setHud(frozen2dHud);
      staged<Sim>(
        useSimStore,
        {
          mode: 'sandbox',
          examFinished: false,
          modality: '2d',
          frozen: true,
          activeTool: 'none',
          measurements: a4cPair,
        },
        () => {
          staged<HudState>(useHudStore, { hud: frozen2dHud }, () => {
            const barHtml = renderToStaticMarkup(createElement(ChamberPhaseBar));
            assert.match(barHtml, /Simpson A4C/);
            assert.match(barHtml, /FEVI 24%/);
            const totalPct = hubPctMatches.length + (barHtml.match(/24%/g)?.length ?? 0);
            assert.equal(totalPct, 2, 'total screen FEVI 24% readouts = 2 (on-image bar + group header KPI)');
          });
        },
      );
    } finally {
      useHudStore.getState().setHud(origHud);
    }

    // When upgraded to biplane (A4C + A2C), header shows biplane EF and per-plane tiles show distinct plane EFs
    const a2cPair = makeSimpsonPair('a2c', 230, 165, 30);
    const biplaneHtml = renderHub({
      measurements: [...a4cPair, ...a2cPair],
      modality: '2d',
      currentViewId: 'a2c',
    });
    assert.match(biplaneHtml, /FEVI biplana/);
    assert.match(biplaneHtml, /FEVI biplana 26%/);
    assert.match(biplaneHtml, /data-auto-action="lv-a4c"[^>]*><span class="auto-tile-name">Simpson · A4C<\/span><span class="auto-tile-val">24%<\/span>/);
    assert.match(biplaneHtml, /data-auto-action="lv-a2c"[^>]*><span class="auto-tile-name">Simpson · A2C<\/span><span class="auto-tile-val">28%<\/span>/);
    assert.doesNotMatch(biplaneHtml, /Completar Simpson con/);

    // Stale scalars cannot authorize a biplane EF when both ES contours duplicate ED.
    const noncontracting = [a4cPair, a2cPair].flatMap(([ed, es]) => [ed!, { ...es!, geometry: ed!.geometry }]);
    assert.doesNotMatch(renderHub({ measurements: noncontracting, currentViewId: 'a2c' }), /FEVI biplana/);
  });
});

describe('R31.4 — CMM sweep-speed hint & synchronized acquireLvotWindow Color status', () => {
  it('shows discreet 100 mm/s Vp sweep hint in live non-exam CMM when sweep < 100, hidden at 100 / frozen / exam', () => {
    const baseSpectral = useSimStore.getInitialState().spectral;

    for (const sweep of [25, 50]) {
      staged<Sim>(
        useSimStore,
        {
          mode: 'sandbox',
          examFinished: false,
          modality: 'cmm',
          frozen: false,
          spectral: { ...baseSpectral, sweepSpeedMmPerS: sweep },
        },
        () => {
          const html = renderToStaticMarkup(createElement(DopplerTab));
          assert.match(html, /data-testid="cmm-sweep-hint"/, `CMM sweep=${sweep} shows hint`);
          assert.match(html, /100 mm\/s rec\. para Vp/);
        },
      );
    }

    // Hidden at 100 mm/s, when frozen, in exam mode, or in standard M-mode / spectral modalities
    for (const [label, patch] of [
      ['100 mm/s', { mode: 'sandbox', modality: 'cmm', frozen: false, spectral: { ...baseSpectral, sweepSpeedMmPerS: 100 } }],
      ['frozen CMM', { mode: 'sandbox', modality: 'cmm', frozen: true, spectral: { ...baseSpectral, sweepSpeedMmPerS: 50 } }],
      ['exam CMM', { mode: 'exam', modality: 'cmm', frozen: false, spectral: { ...baseSpectral, sweepSpeedMmPerS: 50 } }],
      ['standard M-mode', { mode: 'sandbox', modality: 'm-mode', frozen: false, spectral: { ...baseSpectral, sweepSpeedMmPerS: 50 } }],
      ['PW spectral', { mode: 'sandbox', modality: 'pw', frozen: false, spectral: { ...baseSpectral, sweepSpeedMmPerS: 50 } }],
    ] as const) {
      staged<Sim>(useSimStore, { examFinished: false, ...(patch as Partial<Sim>) }, () => {
        const html = renderToStaticMarkup(createElement(DopplerTab));
        assert.doesNotMatch(html, /cmm-sweep-hint|100 mm\/s rec\. para Vp/, `${label} must hide CMM sweep hint`);
      });
    }
  });

  it('switches modality to color BEFORE emitting "localizando el flujo subaórtico con color…" in acquireLvotWindow', async (t) => {
    const orig = useSimStore.getState();
    const origHud = useHudStore.getState().hud;
    const events: Array<{ phaseLabel: string; modality: Sim['modality'] }> = [];
    let pump: ReturnType<typeof setInterval> | null = null;
    try {
      cancelGuidedAutoMeasure();
      useSimStore.setState({
        ...orig,
        mode: 'sandbox',
        examFinished: false,
        modality: '2d',
        frozen: false,
        presetAnim: null,
      });

      const probe = useSimStore.getState().probe;
      t.mock.method(frameBus, 'request', async (req: { kind: string }) => {
        if (req.kind === 'lvotSurvey') {
          return {
            kind: 'lvotSurvey',
            aim: {
              control: probe,
              pwControl: probe,
              cwGate: { thetaRad: 0.02, depthCm: 8.5 },
              gates: [
                { thetaRad: 0.02, depthCm: 7.0 },
                { thetaRad: 0.02, depthCm: 8.0 },
                { thetaRad: 0.02, depthCm: 9.0 },
              ],
            },
          };
        }
        // Cancel cleanly right after Color localization begins so the test finishes immediately
        return null;
      });

      let frameId = 1;
      pump = setInterval(() => {
        frameId++;
        const st = useSimStore.getState();
        useHudStore.getState().setHud({
          frameId,
          timeS: frameId * 0.05,
          phase: 0.2,
          rrS: 0.8,
          beatIndex: 1,
          frozen: st.frozen,
          cineLength: 10,
          cineWindow: { startS: 0, endS: 1, frameS: frameId * 0.05 },
          view: { bestViewId: 'a5c', score: 92, components: { gain: 0.9 } },
          sector: SECTOR,
          strip: CW_STRIP,
          gate: null,
          acquisition: {
            modality: st.modality,
            caseId: st.caseId,
            sessionEpoch: st.sessionEpoch,
            probe: st.probe,
            patient: st.patient,
            settings: st.settings,
            color: st.color,
            spectral: st.spectral,
            cursorThetaRad: st.cursorThetaRad,
            gateDepthCm: st.gateDepthCm,
            stripAcquisitionId: 1,
            phaseMarks: STANDARD_MARKS,
          },
        } as unknown as SimOutput);
      }, 6);

      const deps = {} as OrchestratorDeps;
      const run = runGuidedAutoMeasure(
        'lvot-peak-velocity',
        (progress) => {
          if (!progress) return;
          events.push({ phaseLabel: progress.phaseLabel, modality: useSimStore.getState().modality });
          if (progress.phaseLabel.includes('con color')) {
            cancelGuidedAutoMeasure();
          }
        },
        deps,
      );
      await run;

      const colorEmit = events.find((e) => e.phaseLabel.includes('con color'));
      assert.ok(colorEmit, `expected a Color localization progress event, saw: ${JSON.stringify(events)}`);
      assert.equal(
        colorEmit.modality,
        'color',
        'modality MUST already be "color" when announcing Color localization (never "2d")',
      );
      const prepEmit = events.find((e) => e.phaseLabel.includes('2D'));
      assert.ok(prepEmit && prepEmit.modality === '2d', '2D survey preparation emits while modality is "2d"');
    } finally {
      if (pump) clearInterval(pump);
      cancelGuidedAutoMeasure();
      t.mock.restoreAll();
      useHudStore.getState().setHud(origHud);
      useSimStore.setState(orig, true);
    }
  });
});

describe('R31.4 — Blind exam mode strict privacy guard', () => {
  it('leaks ZERO neck, phase, PISA, view, or pathology filtering/hints in exam mode', () => {
    const sysMrHud = makeFrozenColorHud({
      viewId: 'a4c',
      phase: 0.22,
      mitralNeck: { x: 300, y: 210, dx: 0, dy: 1 },
      aorticNeck: null,
      caseId: 'hfref-severe-mr',
    });
    const diaArHud = makeFrozenColorHud({
      viewId: 'plax',
      phase: 0.54,
      aorticNeck: { x: 290, y: 175, dx: -0.6, dy: 0.8 },
      mitralNeck: null,
      caseId: 'aortic-regurgitation-severe',
    });

    // 1) frozenImageSpecs returns [] in exam mode regardless of neck/phase/pisaPrepared/requiredIds
    assert.deepEqual(frozenImageSpecs([], sysMrHud, false, ['mr-pisa-radius'], { pisaPrepared: true }), []);
    assert.deepEqual(frozenImageSpecs([], diaArHud, false, ['ar-vena-contracta'], { pisaPrepared: false }), []);

    // 2) contextualSpecs with showViewFeedback: false stays strictly neutral (ignores necks, phase, pisaPrepared, requiredIds, CW phaseAngleDeg)
    const neutralPlax = contextualSpecs('plax', 'color', [], null, [], { showViewFeedback: false });
    const examPlaxWithAr = contextualSpecs('plax', 'color', [], null, ['ar-vena-contracta'], {
      showViewFeedback: false,
      aorticNeck: { x: 290, y: 175, dx: -0.6, dy: 0.8 },
      mitralNeck: null,
      phase: 0.54,
      phaseMarks: STANDARD_MARKS,
      pisaPrepared: true,
    });
    assert.deepEqual(
      examPlaxWithAr.map((s) => s.id),
      neutralPlax.map((s) => s.id),
      'exam contextualSpecs must ignore aorticNeck, phase, pisaPrepared, and requiredIds',
    );

    const examCw = contextualSpecs(
      'a3c',
      'cw',
      [],
      {
        structure: Structure.AorticValve,
        tissue: 1,
        flowPresent: true,
        flowAngleDeg: 18,
        phaseAngleDeg: { systole: 18, diastole: null },
        cwMitralCoreMps: 0,
        lineStructures: [Structure.LvCavity, Structure.Lvot, Structure.AorticValve],
      },
      ['av-vti'],
      { showViewFeedback: false },
    );
    const neutralCw = contextualSpecs(
      'a3c',
      'cw',
      [],
      {
        structure: Structure.AorticValve,
        tissue: 1,
        flowPresent: true,
        flowAngleDeg: 18,
        lineStructures: [Structure.LvCavity, Structure.Lvot, Structure.AorticValve],
      },
      [],
      { showViewFeedback: false },
    );
    assert.deepEqual(
      examCw.map((s) => s.id),
      neutralCw.map((s) => s.id),
      'exam contextualSpecs must not leak CW phaseAngleDeg or requiredIds filtering',
    );

    // 3) UI surfaces in exam mode render zero hints/Preparar PISA/En [Vista]/CMM sweep cue
    const origHud = useHudStore.getState().hud;
    const baseUi = useSimStore.getInitialState().ui;
    const baseSpectral = useSimStore.getInitialState().spectral;
    try {
      useHudStore.getState().setHud(sysMrHud);
      staged<Sim>(
        useSimStore,
        {
          mode: 'exam',
          examFinished: false,
          modality: 'color',
          frozen: true,
          activeTool: 'none',
          targetViewId: 'a4c',
          pisaPrepared: false,
          ui: { ...baseUi, measureSection: 'medir' },
          spectral: { ...baseSpectral, sweepSpeedMmPerS: 50 },
        },
        () => {
          staged<HudState>(useHudStore, { hud: sysMrHud }, () => {
            assert.equal(renderToStaticMarkup(createElement(FrozenMeasureStrip)), '');
            assert.doesNotMatch(renderToStaticMarkup(createElement(DopplerTab)), /Preparar PISA/);
            assert.doesNotMatch(
              renderToStaticMarkup(createElement(MeasureTab)),
              /view-suggested-measures|auto-view-suggest/,
            );
          });
        },
      );
    } finally {
      useHudStore.getState().setHud(origHud);
    }
  });
});
