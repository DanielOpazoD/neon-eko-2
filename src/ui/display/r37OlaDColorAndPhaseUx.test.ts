import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { useHudStore, useSimStore } from '@/app/store';
import type { PhaseMarks, SimOutput } from '@/simulator/core/protocol';
import { DEFAULT_COLOR } from '@/simulator/doppler/color/colorDoppler';
import { computeSectorMapping, type SectorMapping } from '@/simulator/renderer/scanConvert';
import { contextualSpecs, frozenImageSpecs } from '../console/measureContext';
import { computeColorBarGeometry } from './colorBarOverlay';
import { hitTestDopplerScaleControl, sectorDepthRulerEdge } from './dopplerScaleHandles';
import { FrozenMeasureStrip } from './FrozenMeasureStrip';

const MARKS: PhaseMarks = {
  ejectionStart: 0.08,
  ejectionEnd: 0.38,
  endSystole: 0.4,
  tricuspidOpen: 0.48,
  mitralOpen: 0.52,
  eEnd: 0.7,
  aStart: 0.82,
  aEnd: 0.96,
  hasAWave: true,
};

const SECTOR: SectorMapping = {
  width: 780,
  height: 650,
  apexX: 390,
  apexY: 24,
  pxPerCm: 38,
  depthCm: 16,
  sectorRad: (80 * Math.PI) / 180,
  invertLR: false,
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

function makeHud(
  viewId: string,
  phase: number,
  modality: '2d' | 'color' | 'm-mode' = '2d',
  extra: Partial<SimOutput> = {},
): SimOutput {
  return {
    frozen: true,
    frameId: 50,
    phase,
    timeS: 2.0,
    beatIndex: 2,
    rrS: 0.85,
    cineLength: 60,
    cineWindow: { startS: 1.0, endS: 2.5, frameS: 2.0 },
    sector: { ...SECTOR, x: 0, y: 0 },
    strip: {
      kind: modality === 'm-mode' ? 'm-mode' : null,
      x: 0,
      y: 480,
      width: 640,
      height: modality === 'm-mode' ? 180 : 0,
      columns: 640,
      headColumn: 400,
      topValue: 0,
      bottomValue: modality === 'm-mode' ? 16 : 0,
      secondsPerColumn: 0.005,
    },
    view: { bestViewId: viewId, score: 94, components: { gain: 0.9 } },
    gate: null,
    acquisition: {
      modality,
      caseId: 'normal-excellent-window',
      sessionEpoch: 1,
      color: DEFAULT_COLOR,
      phaseMarks: MARKS,
    },
    ...extra,
  } as unknown as SimOutput;
}

describe('R37 Ola D — Phase-congruent 2D/Color frozen chips, AMM guard, and Color bar clearance', () => {
  it('D1: promotes 2D measurements matching evaluateTechnique phase windows (including pre-opening LA/RA), renders FrozenMeasureStrip, and stays neutral in exam / NaN', () => {
    // 1. PLAX ED -> ED calipers first (preserving MEASURE_CHAINS order)
    assert.deepEqual(
      frozenImageSpecs([], makeHud('plax', 0.0), true, ['lv-edd', 'ivsd', 'lvpwd']).map((s) => s.id),
      ['ivsd', 'lv-edd', 'lvpwd'],
    );

    // 2. PLAX ES -> DTSVI & AI AP promoted ahead of ED calipers, and reflected in rendered FrozenMeasureStrip
    const plaxEsHud = makeHud('plax', 0.43);
    const plaxEs = frozenImageSpecs([], plaxEsHud, true, ['lv-edd', 'ivsd', 'lvpwd', 'lv-esd', 'la-ap']).map((s) => s.id);
    assert.deepEqual(plaxEs.slice(0, 2), ['lv-esd', 'la-ap']);
    staged(
      useSimStore,
      { mode: 'sandbox', examFinished: false, modality: '2d', frozen: true, activeTool: 'none', caseId: 'normal-excellent-window', measurements: [] },
      () =>
        staged(useHudStore, { hud: plaxEsHud }, () => {
          const html = renderToStaticMarkup(createElement(FrozenMeasureStrip));
          assert.ok(html.indexOf('DTSVI') >= 0 && html.indexOf('AI AP') > html.indexOf('DTSVI'));
        }),
    );

    // 3. PLAX mid-systole -> TSVI diameter promoted first
    assert.equal(
      frozenImageSpecs([], makeHud('plax', 0.22), true, ['lv-edd', 'ivsd', 'lvot-diameter'])[0]?.id,
      'lvot-diameter',
    );

    // 4. PSAX-pm ES excludes PLAX linear dimensions
    assert.equal(
      frozenImageSpecs([], makeHud('psax-pm', 0.39), true, ['lv-edd', 'ivsd', 'lvpwd'])[0]?.id,
      undefined,
    );

    // 5. A4C & A2C ES vs pre-opening LA/RA windows (matching evaluateTechnique [mitralOpen-0.10, mitralOpen])
    //    At early ES (0.36): lv-esv-simpson & rv-esv match ES, while la-volume (window [0.42, 0.52]) is not yet promoted
    const a4cEarlyEs = frozenImageSpecs([], makeHud('a4c', 0.36), true, ['lv-edv-simpson', 'lv-esv-simpson', 'la-volume']).map((s) => s.id);
    assert.equal(a4cEarlyEs[0], 'lv-esv-simpson');
    assert.notEqual(a4cEarlyEs[1], 'la-volume', 'early ES before [mitralOpen-0.10] must not prematurely promote la-volume');

    //    At late pre-opening (0.50, past ES 0.45 but inside [mitralOpen-0.10, mitralOpen] = [0.42, 0.52]): la-volume is promoted first!
    const a4cPreOpen = frozenImageSpecs([], makeHud('a4c', 0.5), true, ['lv-edv-simpson', 'lv-esv-simpson', 'la-volume']).map((s) => s.id);
    assert.equal(a4cPreOpen[0], 'la-volume');

    //    A2C at 0.43 (inside both ES [0.33, 0.45] and LA pre-opening [0.42, 0.52]) promotes VTS Simpson & Vol AI
    const a2cEs = frozenImageSpecs([], makeHud('a2c', 0.43), true, ['lv-edv-simpson', 'lv-esv-simpson', 'la-volume']).map((s) => s.id);
    assert.deepEqual(a2cEs.slice(0, 2), ['lv-esv-simpson', 'la-volume']);

    //    RV-focused at 0.47 (inside [tricuspidOpen-0.10, tricuspidOpen] = [0.38, 0.48]) promotes Área AD ahead of ED RV
    const rvPreTv = frozenImageSpecs([], makeHud('rv-focused', 0.47), true, ['rv-edv', 'rv-esv', 'rv-basal', 'ra-area']).map((s) => s.id);
    assert.equal(rvPreTv[0], 'ra-area');

    // 6. Edge phases (NaN, wrap <0 / >1, missing phaseMarks) & blind exam mode stay safe and strictly neutral
    assert.deepEqual(
      frozenImageSpecs([], makeHud('plax', Number.NaN), true, []).map((s) => s.id),
      ['ivsd', 'lv-edd', 'lvpwd'],
    );
    assert.deepEqual(
      frozenImageSpecs([], makeHud('plax', -0.02), true, []).map((s) => s.id),
      ['ivsd', 'lv-edd', 'lvpwd'],
    );
    assert.deepEqual(
      contextualSpecs('plax', '2d', [], null, ['lv-esd'], { showViewFeedback: false, phase: 0.39, phaseMarks: MARKS }).map((s) => s.id),
      ['ivsd', 'lv-edd', 'lvpwd'],
    );
  });

  it('D2: suppresses mismatched VC IAo / VC IM on evaluated no-neck Color frames while preserving off-phase PISA IM guidance and active MR/AR flows', () => {
    // 1. Diastolic A4C Color (e.g. mitral stenosis flame) with mitralNeck === null -> omits VC IM while keeping PISA IM off-phase cue, without Área AD
    const msDiaA4c = makeHud('a4c', 0.6, 'color', { mitralNeck: null, aorticNeck: null });
    const msChips = frozenImageSpecs([], msDiaA4c, true, []).map((s) => s.id);
    assert.equal(msChips.includes('mr-vena-contracta'), false);
    assert.ok(msChips.includes('mr-pisa-radius') && !msChips.includes('ra-area'));

    // 2. Systolic PLAX Color with aorticNeck === null -> omits diastolic VC IAo (never advertises AR on systolic MR/HOCM)
    const sysPlaxNoAr = makeHud('plax', 0.22, 'color', { mitralNeck: null, aorticNeck: null });
    assert.equal(
      frozenImageSpecs([], sysPlaxNoAr, true, []).some((s) => s.id === 'ar-vena-contracta'),
      false,
    );

    // 3. Diastolic PLAX Color with aorticNeck === null & mitralNeck === null (non-AR case) -> omits both VC IAo and VC IM, keeps off-phase PISA IM
    const diaPlaxNoJets = makeHud('plax', 0.6, 'color', { mitralNeck: null, aorticNeck: null });
    const diaPlaxChips = frozenImageSpecs([], diaPlaxNoJets, true, []).map((s) => s.id);
    assert.equal(diaPlaxChips.includes('ar-vena-contracta'), false);
    assert.equal(diaPlaxChips.includes('mr-vena-contracta'), false);
    assert.ok(diaPlaxChips.includes('mr-pisa-radius'));

    // 4. Diastolic PLAX AR (required ar-vena-contracta, even before neck detection) retains VC IAo
    const diaPlaxArReq = frozenImageSpecs([], diaPlaxNoJets, true, ['ar-vena-contracta']).map((s) => s.id);
    assert.ok(diaPlaxArReq.includes('ar-vena-contracta'));

    // 5. Exam mode ignores all neck/phase suppression
    const examColor = contextualSpecs('plax', 'color', [], null, [], {
      showViewFeedback: false,
      mitralNeck: null,
      aorticNeck: null,
      phase: 0.22,
      phaseMarks: MARKS,
    }).map((s) => s.id);
    assert.ok(examColor.includes('ar-vena-contracta'));
  });

  it('D3: keeps the vertical Color bar clear of depth ruler numerals across desktop inward, outward 900-1024 px, and mobile viewports with 1:1 hit-testing', () => {
    const map = (w: number, h: number, deg: number) =>
      computeSectorMapping({ lines: 160, samples: 256, depthCm: 16, sectorRad: (deg * Math.PI) / 180, elevationSamples: 1, focusCm: 8 }, w, h, false);

    // 1. Desktop inward (780x650, 80° and 100°)
    for (const deg of [80, 100]) {
      const m = map(780, 650, deg);
      const { rightX, inward } = sectorDepthRulerEdge(m, 780);
      assert.equal(inward, true);
      const g = computeColorBarGeometry('color', DEFAULT_COLOR, m, 780, 650, rightX, inward, 68);
      assert.equal(g.horizontal, false);
      assert.ok(g.bx + g.bw + 8 <= rightX - 26 - 8, `${deg}° inward: right grip too close to depth numerals`);
    }

    // 2. Desktop outward narrow-right-margin band (900x650 @ 80° and 1024x650 @ 100°): never collides with [rightX, rightX+36]
    for (const [w, deg] of [
      [900, 80],
      [1024, 100],
    ] as const) {
      const m = map(w, 650, deg);
      const { rightX, inward } = sectorDepthRulerEdge(m, w);
      assert.equal(inward, false);
      const g = computeColorBarGeometry('color', DEFAULT_COLOR, m, w, 650, rightX, inward, 68);
      const clearLeft = g.bx + g.bw + 8 <= rightX;
      const clearRight = g.bx - 42 >= rightX + 36;
      assert.ok(clearLeft || clearRight, `${w}px@${deg}° outward: bar [${g.bx}..${g.bx + g.bw}] collided with ruler at ${rightX}`);
    }

    // 3. Narrow mobile (320x420 @ 80°) keeps compact inset rightX - 30 instead of pushing further into the cone
    const mob = map(320, 420, 80);
    const mobEdge = sectorDepthRulerEdge(mob, 320);
    const gMob = computeColorBarGeometry('color', DEFAULT_COLOR, mob, 320, 420, mobEdge.rightX, mobEdge.inward, 64);
    assert.equal(gMob.bx, mobEdge.rightX - 30 - gMob.bw);

    // 4. Hit-testing stays 1:1 with computeColorBarGeometry
    const { rightX, inward } = sectorDepthRulerEdge(SECTOR, SECTOR.width);
    const g = computeColorBarGeometry('color', DEFAULT_COLOR, SECTOR, SECTOR.width, SECTOR.height, rightX, inward, 68);
    const hit = hitTestDopplerScaleControl(
      { x: g.bx + g.bw / 2, y: g.yZero },
      {
        frozen: false,
        acquisition: undefined,
        sector: { ...SECTOR, x: 0, y: 0 },
        strip: { kind: null, x: 0, y: 650, width: 780, height: 0, topValue: 0, bottomValue: 0, columns: 0, headColumn: 0, secondsPerColumn: 0.005 },
        width: SECTOR.width,
        height: SECTOR.height,
      },
      'color',
      DEFAULT_COLOR,
      68,
    );
    assert.equal(hit?.id, 'color-baseline');
  });

  it('D4: omits radial-only TAPSE & MAPSE chips on frozen off-axis AMM (via strip.anatomical or acquisition flag) while keeping PLAX AMM calipers and standard M-mode', () => {
    assert.ok(frozenImageSpecs([], makeHud('rv-focused', 0.2, 'm-mode'), true, ['tapse']).some((s) => s.id === 'tapse'));

    // Via strip.anatomical on RV-focused and A4C -> omits both TAPSE and MAPSE
    const ammRv = makeHud('rv-focused', 0.2, 'm-mode', {
      strip: { ...makeHud('rv-focused', 0.2, 'm-mode').strip, anatomical: true, anatomicalAngleDeg: 28 },
    });
    assert.deepEqual(frozenImageSpecs([], ammRv, true, ['tapse']), []);

    const ammA4c = makeHud('a4c', 0.2, 'm-mode', {
      strip: { ...makeHud('a4c', 0.2, 'm-mode').strip, anatomical: true, anatomicalAngleDeg: 35 },
    });
    assert.deepEqual(frozenImageSpecs([], ammA4c, true, ['tapse', 'mapse']), []);

    // Via acquisition.anatomicalMmode.enabled even when strip.anatomical is absent
    const baseA4c = makeHud('a4c', 0.2, 'm-mode');
    const ammAcqFlag: SimOutput = {
      ...baseA4c,
      acquisition: {
        ...baseA4c.acquisition!,
        anatomicalMmode: { enabled: true, x1Cm: -1, y1Cm: 5, x2Cm: 1, y2Cm: 12, angleDeg: 22 },
      },
    } as unknown as SimOutput;
    staged(
      useSimStore,
      { mode: 'sandbox', examFinished: false, modality: 'm-mode', frozen: true, activeTool: 'none', measurements: [] },
      () =>
        staged(useHudStore, { hud: ammAcqFlag }, () => {
          assert.equal(renderToStaticMarkup(createElement(FrozenMeasureStrip)), '');
        }),
    );

    // PLAX AMM preserves linear calipers (SIVd, DTDVI, PPd)
    const ammPlax = makeHud('plax', 0.0, 'm-mode', {
      strip: { ...makeHud('plax', 0.0, 'm-mode').strip, anatomical: true, anatomicalAngleDeg: 14 },
    });
    assert.deepEqual(
      frozenImageSpecs([], ammPlax, true, []).map((s) => s.id),
      ['ivsd', 'lv-edd', 'lvpwd'],
    );
  });
});
