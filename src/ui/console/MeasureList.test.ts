import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import type { FrameAcquisition } from '@/simulator/core/protocol';
import type { Measurement } from '@/simulator/measurements/types';
import type { SectorMapping } from '@/simulator/renderer/scanConvert';
import { deriveCalculations } from '@/education/report';
import {
  CapturasWorksheet,
  derivedCopyText,
  derivedPresentationMap,
  derivedRangeFlags,
  MeasureList,
  OneClickAutoHub,
} from './MeasureTab';

const sector = { width: 40, height: 30, apexX: 20, apexY: 0, pxPerCm: 5, depthCm: 16, sectorRad: 1.4, invertLR: false } as SectorMapping;
const row = (id: string, measurementId: string | null, label: string, extra: Partial<Measurement> = {}): Measurement => ({
  id, kind: 'linear', measurementId, label, value: 3.81, units: 'cm', modality: '2d', sourceViewId: 'plax', viewScore: 90,
  frameId: 12, phase: 0, timeS: 1.2, geometry: [], imageQualityScore: 80, userAssisted: true, referenceGuidelineIds: [],
  createdAt: '', ...extra,
});
const render = (measurements: Measurement[], cineWindow: { startS: number; endS: number } | null = null) =>
  renderToStaticMarkup(createElement(MeasureList, {
    s: { measurements, removeMeasurement: () => {}, clearMeasurements: () => {}, closed: false },
    showView: false, displayedFrameId: null, cineWindow, onInspect: () => {},
  }));
// [shown, full name on hover]; a title that is already the full name has no hover (null)
const titles = (html: string) =>
  [...html.matchAll(/<span class="m-title-line"><span(?: data-tip="([^"]*)" aria-label="[^"]*" role="img")?>([^<]*)</g)]
    .map(m => [m[2], m[1] ?? null]);

describe('study measurement list', () => {
  it('prints the peak ΔP under a CW velocity only, not under PW inflow or TDI', () => {
    const v = (id: string, measurementId: string, modality: Measurement['modality'], mps: number) =>
      row(id, measurementId, id, { kind: 'velocity', modality, value: mps, units: 'm/s', derived: { gradientMmHg: 4 * mps * mps } });
    const html = render([v('e', 'mitral-e', 'pw', 0.8), v('es', 'e-prime-septal', 'tdi', 0.107), v('tr', 'tr-vmax', 'cw', 2.5)]);
    assert.match(html, /ΔP 25 mmHg/);
    assert.equal(html.match(/ΔP \d/g)?.length, 1);
  });

  it('titles rows with the image chip abbreviation and keeps the full name on hover', () => {
    const html = render([
      row('a', 'lv-edd', 'Diámetro telediastólico del VI (DTDVI)'),
      row('b', 'tr-vmax', 'Velocidad máxima de la insuficiencia tricuspídea', { modality: 'cw', units: 'm/s' }),
      row('c', 'ar-vmax', 'Velocidad máxima de la insuficiencia aórtica', { modality: 'cw', units: 'm/s' }),
      row('d', null, 'Distancia'),
    ]);
    assert.deepEqual(titles(html), [
      ['DTDVI', 'Diámetro telediastólico del VI (DTDVI)'],
      ['Vmax IT', 'Velocidad máxima de la insuficiencia tricuspídea'],
      ['Vmax IAo', 'Velocidad máxima de la insuficiencia aórtica'],
      ['Distancia', null],
    ]);
  });

  it('offers «Ver» while the cine holds the frame and «Ver trazado» for the kept image after', () => {
    const kept = row('a', 'lv-edd', 'DTDVI', { captureSector: sector, evidence: { png: 'data:image/jpeg;base64,AA==', sector } });
    const inCine = render([kept], { startS: 0, endS: 3 });
    assert.match(inCine, />Ver</);
    assert.doesNotMatch(inCine, /Ver trazado/);
    const after = render([kept], { startS: 5, endS: 8 });
    assert.match(after, />Ver trazado</);
    assert.doesNotMatch(render([{ ...kept, evidence: undefined }], { startS: 5, endS: 8 }), /Ver/);
  });

  it('switches from «Ver» to «Ver trazado» when active modality or study no longer matches the measurement', () => {
    const acq2d = { caseId: 'normal-excellent-window', sessionEpoch: 1, anatomy: 'analytic', modality: '2d' } as FrameAcquisition;
    const kept = row('a', 'lv-edd', 'DTDVI', {
      modality: '2d',
      captureSector: sector,
      acquisition: acq2d,
      evidence: { png: 'data:image/jpeg;base64,AA==', sector },
    });
    const renderWith = (
      modality: '2d' | 'pw' | 'color',
      hudAcquisition?: FrameAcquisition,
      displayedFrameId: number | null = null,
    ) =>
      renderToStaticMarkup(createElement(MeasureList, {
        s: { measurements: [kept], removeMeasurement: () => {}, clearMeasurements: () => {}, closed: false, modality },
        showView: true,
        displayedFrameId,
        cineWindow: { startS: 0, endS: 3 },
        hudAcquisition,
        onInspect: () => {},
      }));

    // Same study & modality -> live «Ver» (or «En vista» on the displayed frame)
    assert.match(renderWith('2d', acq2d), />Ver</);
    assert.match(renderWith('2d', acq2d, kept.frameId), />En vista</);

    // Modality changed to PW or Color -> inoperative «Ver» is replaced by «Ver trazado», and row is not «on-screen»
    const switchedPw = renderWith('pw', { ...acq2d, modality: 'pw' } as FrameAcquisition, kept.frameId);
    assert.match(switchedPw, />Ver trazado</);
    assert.doesNotMatch(switchedPw, />Ver</);
    assert.doesNotMatch(switchedPw, />En vista</);
    assert.doesNotMatch(switchedPw, /class="measure-row on-screen"/);

    const switchedColor = renderWith('color', { ...acq2d, modality: 'color' } as FrameAcquisition);
    assert.match(switchedColor, />Ver trazado</);
    assert.doesNotMatch(switchedColor, />Ver</);

    // Different study (sessionEpoch or caseId) -> falls back to «Ver trazado»
    const otherSession = renderWith('2d', { ...acq2d, sessionEpoch: 2 } as FrameAcquisition, kept.frameId);
    assert.match(otherSession, />Ver trazado</);
    assert.doesNotMatch(otherSession, />Ver</);
  });

  it('matches a 2D/free caliper captured on a frozen Color frame against acquisition.modality (true in Color, false in 2D/PW)', () => {
    const acqColor = {
      caseId: 'normal-excellent-window',
      sessionEpoch: 1,
      anatomy: 'analytic',
      modality: 'color',
    } as FrameAcquisition;
    // measurementTools collapses 2D/free calipers taken on a Color frame to modality: '2d' while keeping acquisition.modality: 'color'
    const caliperOnColor = row('c-on-color', 'lv-edd', 'DTDVI', {
      modality: '2d',
      captureSector: sector,
      acquisition: acqColor,
      evidence: { png: 'data:image/jpeg;base64,AA==', sector },
    });
    const renderAt = (
      modality: 'color' | '2d' | 'pw',
      hudAcquisition: FrameAcquisition,
      displayedFrameId: number | null,
    ) =>
      renderToStaticMarkup(createElement(MeasureList, {
        s: { measurements: [caliperOnColor], removeMeasurement: () => {}, clearMeasurements: () => {}, closed: false, modality },
        showView: true,
        displayedFrameId,
        cineWindow: { startS: 0, endS: 3 },
        hudAcquisition,
        onInspect: () => {},
      }));

    // On the Color frame where it was captured: onScreen & canInspect are true
    const onColorSameFrame = renderAt('color', acqColor, caliperOnColor.frameId);
    assert.match(onColorSameFrame, /class="measure-row on-screen"/);
    assert.match(onColorSameFrame, />En vista</);
    const onColorOtherFrame = renderAt('color', acqColor, caliperOnColor.frameId + 1);
    assert.match(onColorOtherFrame, />Ver</);
    assert.doesNotMatch(onColorOtherFrame, /Ver trazado/);

    // Switched to 2D or PW: falls back to «Ver trazado» and never highlights as on-screen
    for (const otherMod of ['2d', 'pw'] as const) {
      const html = renderAt(otherMod, { ...acqColor, modality: otherMod } as FrameAcquisition, caliperOnColor.frameId);
      assert.match(html, />Ver trazado</, `${otherMod}: falls back to Ver trazado`);
      assert.doesNotMatch(html, />Ver</, `${otherMod}: no inoperative Ver`);
      assert.doesNotMatch(html, />En vista</, `${otherMod}: no stale En vista`);
      assert.doesNotMatch(html, /class="measure-row on-screen"/, `${otherMod}: not on-screen`);
    }
  });
});

describe('Capturas derived values', () => {
  it('carry the report\'s range pill, and «Copiar» says it in one word', () => {
    const la = row('a', 'la-volume', 'Volumen AI', { kind: 'volume', value: 74, units: 'mL', sourceViewId: 'a4c' });
    const derived = deriveCalculations([la], 1.8);
    const flags = derivedRangeFlags(derived, { sex: 'male', ageYears: 50 }, false);
    assert.equal(flags.get('la-volume-index'), 'alto');
    assert.match(derivedCopyText(derived, flags), /: 41 mL\/m² \(alto\)/);
    // a normal atrium: no pill, no word
    const normal = deriveCalculations([{ ...la, value: 50 }], 1.8);
    const none = derivedRangeFlags(normal, { sex: 'male', ageYears: 50 }, false);
    assert.equal(none.get('la-volume-index'), null);
    assert.doesNotMatch(derivedCopyText(normal, none), /alto|bajo/);
  });

  it('displays report-consistent precision for borderline derived values in Capturas and derivedCopyText', () => {
    // 61.92 mL / 1.8 m² = 34.4 mL/m² (borderline > 34 threshold): raw d.value rounds to "34 mL/m²",
    // whereas reportSections shows "34,4 mL/m²" so the number agrees with its "alto" pill.
    const la = row('a', 'la-volume', 'Volumen AI', { kind: 'volume', value: 61.92, units: 'mL', sourceViewId: 'a4c' });
    const derived = deriveCalculations([la], 1.8);
    const lavi = derived.find((d) => d.id === 'la-volume-index')!;
    assert.equal(lavi.value, '34 mL/m²');

    const truth = { sex: 'male' as const, ageYears: 50, bsaM2: 1.8 };
    const presentation = derivedPresentationMap(derived, truth, false);
    assert.deepEqual(presentation.get('la-volume-index'), { value: '34,4 mL/m²', flag: 'alto' });
    assert.match(derivedCopyText(derived, presentation), /: 34,4 mL\/m² \(alto\)/);

    const html = renderToStaticMarkup(
      createElement(CapturasWorksheet, {
        s: {
          captures: [],
          measurements: [la],
          removeCapture: () => {},
          removeMeasurement: () => {},
          clearMeasurements: () => {},
          truth: truth as never,
          closed: false,
        },
        showView: true,
        showIdentity: true,
        displayedFrameId: null,
        cineWindow: null,
        onInspect: () => {},
        onBackToMeasure: () => {},
        onOpenReport: () => {},
      }),
    );
    assert.match(html, /34,4 mL\/m².*<span class="pill warn">alto<\/span>/);
    assert.doesNotMatch(html, />34 mL\/m²\s*<span class="pill warn">alto<\/span>/);
  });
});

describe('OneClickAutoHub console E/e′ suppression in mitral stenosis', () => {
  const renderHub = (measurements: Measurement[]) =>
    renderToStaticMarkup(createElement(OneClickAutoHub, {
      measurements,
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
      onSelectView: () => {},
    }));

  const filling = () => [
    row('e', 'mitral-e', 'E mitral', { kind: 'velocity', modality: 'pw', value: 1.9, units: 'm/s', sourceViewId: 'a4c' }),
    row('es', 'e-prime-septal', 'e′ septal', { kind: 'velocity', modality: 'tdi', value: 8, units: 'cm/s', sourceViewId: 'a4c' }),
    row('el', 'e-prime-lateral', 'e′ lateral', { kind: 'velocity', modality: 'tdi', value: 10, units: 'cm/s', sourceViewId: 'a4c' }),
  ];

  it('identifies single annular sites and suppresses ratios at a 5 mmHg mitral gradient', () => {
    const [e, sept, lat] = filling();
    const septal = renderHub([e!, sept!]);
    const lateral = renderHub([e!, lat!]);
    assert.match(septal, /E\/e′ sept 23\.8/);
    assert.match(lateral, /E\/e′ lat 19\.0/);
    assert.doesNotMatch(septal + lateral, /E\/e′ prom/);
    const cw = row('cw', 'mitral-vti', 'VTI mitral', {
      modality: 'cw', sourceViewId: 'a4c', mitralCwRhythm: 'sinus', rrS: 0.8,
      derived: { meanGradientMmHg: 5 },
    });
    assert.doesNotMatch(renderHub([...filling(), cw]), /E\/e′ (?:sept|lat|prom) /);
  });

  it('suppresses console E/e′ when valid mitral-pht yields MVA ≤ 1.5 cm² and ignores invalid mitral-pht', () => {
    // Without PHT or with non-stenotic PHT (220/100 = 2.2 cm²): E/e′ is shown in header KPI and footer
    const baseHtml = renderHub(filling());
    assert.match(baseHtml, /<span class="auto-group-kpi">E\/e′ prom 21\.1<\/span>/);
    assert.match(baseHtml, /<span>E\/e′ prom 21\.1<\/span>/);
    const nonStenoticPht = row('p1', 'mitral-pht', 'PHT mitral', { kind: 'time', modality: 'cw', value: 100, units: 'ms', sourceViewId: 'a4c' });
    assert.match(renderHub([...filling(), nonStenoticPht]), /<span class="auto-group-kpi">E\/e′ prom 21\.1<\/span>/);

    // Valid stenotic PHT (220/200 = 1.1 cm² ≤ 1.5): E/e′ suppressed in both header KPI and footer
    const stenoticPht = row('p2', 'mitral-pht', 'PHT mitral', { kind: 'time', modality: 'cw', value: 200, units: 'ms', sourceViewId: 'a4c' });
    const msHtml = renderHub([...filling(), stenoticPht]);
    assert.doesNotMatch(msHtml, /E\/e′ (?:prom )?\d/);

    // Invalid stenotic PHT must NOT suppress console E/e′ (matches report.ts)
    const invalidPht = row('p3', 'mitral-pht', 'PHT mitral', {
      kind: 'time', modality: 'cw', value: 200, units: 'ms', sourceViewId: 'a4c',
      technique: { score: 0.2, findings: [{ code: 'view', level: 'invalid', message: 'Vista no válida.' }] },
    });
    const invalidHtml = renderHub([...filling(), invalidPht]);
    assert.match(invalidHtml, /<span class="auto-group-kpi">E\/e′ prom 21\.1<\/span>/);
    assert.match(invalidHtml, /<span>E\/e′ prom 21\.1<\/span>/);
  });

  it('exposes the 1-click ar-pht tile alongside av-vti and displays measured AR PHT / Vmax', () => {
    const emptyHtml = renderHub([]);
    assert.match(emptyHtml, /data-auto-action="ar-pht"/);
    assert.match(emptyHtml, /PHT \/ Vmáx IAo/);
    const withAr = renderHub([
      row('arv', 'ar-vmax', 'Vmax IAo', { kind: 'velocity', modality: 'cw', value: 3.96, units: 'm/s', sourceViewId: 'a3c' }),
      row('arp', 'ar-pht', 'PHT IAo', { kind: 'time', modality: 'cw', value: 182, units: 'ms', sourceViewId: 'a3c' }),
    ]);
    assert.match(withAr, /data-auto-action="ar-pht"[\s\S]*?182 ms/);
    assert.match(withAr, /Vmáx IAo 3\.96 m\/s/);
    assert.match(withAr, /PHT IAo 182 ms/);
  });

  it('ignores invalid protocol rows in derived KPIs and averages multi-beat aortic mean gradient matching report.ts', () => {
    const invalidTech = {
      score: 0.2,
      findings: [{ code: 'view', level: 'invalid' as const, message: 'Vista incorrecta.' }],
    };

    // Invalid LVOT diameter & invalid AV VTI must NOT yield VS, AVA, DVI, or ΔPm
    const invalidContinuityHtml = renderHub([
      row('d-bad', 'lvot-diameter', 'TSVI', { value: 2.2, technique: invalidTech }),
      row('v1', 'lvot-vti', 'VTI TSVI', { kind: 'vti', modality: 'pw', value: 20, units: 'cm' }),
      row('av-bad', 'av-vti', 'VTI VAo', {
        kind: 'vti',
        modality: 'cw',
        value: 95,
        units: 'cm',
        derived: { vmaxMps: 4.5, meanGradientMmHg: 48 },
        technique: invalidTech,
      }),
    ]);
    assert.doesNotMatch(invalidContinuityHtml, /AVA \d/);
    assert.doesNotMatch(invalidContinuityHtml, /VS \d+ mL/);
    assert.doesNotMatch(invalidContinuityHtml, /DVI \d/);
    assert.doesNotMatch(invalidContinuityHtml, /ΔPm \d/);

    // Invalid mitral E/A/e′ must NOT yield E/A or E/e′
    const invalidDiastoleHtml = renderHub([
      row('e-bad', 'mitral-e', 'E mitral', { kind: 'velocity', modality: 'pw', value: 1.5, units: 'm/s', technique: invalidTech }),
      row('a-ok', 'mitral-a', 'A mitral', { kind: 'velocity', modality: 'pw', value: 0.6, units: 'm/s' }),
      row('es-ok', 'e-prime-septal', 'e′ septal', { kind: 'velocity', modality: 'tdi', value: 6, units: 'cm/s' }),
    ]);
    assert.doesNotMatch(invalidDiastoleHtml, /E\/A \d/);
    assert.doesNotMatch(invalidDiastoleHtml, /E\/e′ (?:prom )?\d/);

    // Multi-beat valid AV VTI averages ΔPm across beats (36 & 48 -> 42 mmHg, NOT latest 48 mmHg) and ignores invalid beat
    const multiBeatAvHtml = renderHub([
      row('av1', 'av-vti', 'VTI VAo', {
        kind: 'vti',
        modality: 'cw',
        value: 80,
        units: 'cm',
        beatIndex: 1,
        derived: { vmaxMps: 4.0, meanGradientMmHg: 36 },
      }),
      row('av2', 'av-vti', 'VTI VAo', {
        kind: 'vti',
        modality: 'cw',
        value: 100,
        units: 'cm',
        beatIndex: 2,
        derived: { vmaxMps: 4.6, meanGradientMmHg: 48 },
      }),
      row('av3-bad', 'av-vti', 'VTI VAo', {
        kind: 'vti',
        modality: 'cw',
        value: 140,
        units: 'cm',
        beatIndex: 3,
        derived: { vmaxMps: 5.5, meanGradientMmHg: 72 },
        technique: invalidTech,
      }),
    ]);
    assert.match(multiBeatAvHtml, /<span>ΔPm 42 mmHg<\/span>/);
    assert.doesNotMatch(multiBeatAvHtml, /ΔPm (?:48|72) mmHg/);
  });

  it('requires study and modality compatibility for OneClickAutoHub live phase jump buttons', () => {
    const acq2d = { caseId: 'normal-excellent-window', sessionEpoch: 1, anatomy: 'analytic', modality: '2d' } as FrameAcquisition;
    const simpsonPair = [
      row('ed', 'lv-edv-simpson', 'VTD VI', {
        kind: 'volume', modality: '2d', value: 120, units: 'mL', sourceViewId: 'a4c',
        frameId: 10, timeS: 1.0, captureSector: sector, acquisition: acq2d,
        evidence: { png: 'data:image/png;base64,AA==', sector },
      }),
      row('es', 'lv-esv-simpson', 'VTS VI', {
        kind: 'volume', modality: '2d', value: 48, units: 'mL', sourceViewId: 'a4c',
        frameId: 20, timeS: 1.3, captureSector: sector, acquisition: acq2d,
        evidence: { png: 'data:image/png;base64,AA==', sector },
      }),
    ];
    const renderAt = (modality: '2d' | 'pw', hudAcquisition: FrameAcquisition) =>
      renderToStaticMarkup(createElement(OneClickAutoHub, {
        measurements: simpsonPair,
        modality,
        currentViewId: 'a4c',
        displayedFrameId: 10,
        cineWindow: { startS: 0, endS: 2 },
        hudAcquisition,
        showViewFeedback: true,
        showIdentity: true,
        measureAtSample: false,
        truth: null,
        closed: false,
        runningActionId: null,
        onRun: () => {},
        onInspect: () => {},
        onSelectView: () => {},
      }));

    // In 2D same study: live frame jump tooltip & active highlight on displayed TD frame
    const in2d = renderAt('2d', acq2d);
    assert.match(in2d, /Mostrar fotograma y volumen telediastólico \(TD\) en pantalla/);
    assert.match(in2d, /class="ghost active" aria-pressed="true" data-review-id="ed"/);

    // Switched to PW: falls back to saved trace modal tooltip & clears active state
    const inPw = renderAt('pw', { ...acq2d, modality: 'pw' } as FrameAcquisition);
    assert.match(inPw, /Revisar trazado guardado/);
    assert.doesNotMatch(inPw, /Mostrar fotograma y volumen telediastólico/);
    assert.doesNotMatch(inPw, /data-review-id="ed"[^>]*aria-pressed="true"/);

    // Simpson pair captured on a frozen Color frame (modality collapsed to '2d', acquisition.modality === 'color')
    const acqColor = { ...acq2d, modality: 'color' } as FrameAcquisition;
    const simpsonOnColor = simpsonPair.map((m) => ({ ...m, modality: '2d', acquisition: acqColor }));
    const renderColorPair = (modality: 'color' | '2d' | 'pw', hudAcquisition: FrameAcquisition) =>
      renderToStaticMarkup(createElement(OneClickAutoHub, {
        measurements: simpsonOnColor,
        modality,
        currentViewId: 'a4c',
        displayedFrameId: 10,
        cineWindow: { startS: 0, endS: 2 },
        hudAcquisition,
        showViewFeedback: true,
        showIdentity: true,
        measureAtSample: false,
        truth: null,
        closed: false,
        runningActionId: null,
        onRun: () => {},
        onInspect: () => {},
        onSelectView: () => {},
      }));

    const colorLive = renderColorPair('color', acqColor);
    assert.match(colorLive, /Mostrar fotograma y volumen telediastólico \(TD\) en pantalla/);
    assert.match(colorLive, /class="ghost active" aria-pressed="true" data-review-id="ed"/);

    const colorIn2d = renderColorPair('2d', acq2d);
    assert.match(colorIn2d, /Revisar trazado guardado/);
    assert.doesNotMatch(colorIn2d, /Mostrar fotograma y volumen telediastólico/);
  });
});
