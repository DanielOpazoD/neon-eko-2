import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { useHudStore, useSimStore } from '@/app/store';
import { loadCaseById } from '@/cases';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { heartAnchors } from '@/simulator/anatomy/heartModel';
import { computeHeartPose } from '@/simulator/anatomy/heartPose';
import { Structure } from '@/simulator/anatomy/tissue';
import { cycleStateAt, valveEventTimes } from '@/simulator/cardiac-cycle/cycleModel';
import type { SimOutput } from '@/simulator/core/protocol';
import { recommendStripScale } from '@/simulator/core/strip/autoScale';
import type { AcquiredStripCalibration } from '@/simulator/core/strip/stripCalibration';
import { DEFAULT_COLOR } from '@/simulator/doppler/color/colorDoppler';
import { buildSpectralColumn, SPECTRAL_BINS, spectralDefaultsFor } from '@/simulator/doppler/spectral/spectrum';
import { valveClickSignal } from '@/simulator/doppler/spectral/valveClicks';
import type { Measurement } from '@/simulator/measurements/types';
import { contextualSpecs, frozenImageSpecs } from '@/ui/console/measureContext';
import {
  LVOT_DYNAMIC_CW_START,
  lvotDynamicCwStart,
  shouldRescaleLvotPwStation,
} from '@/ui/display/autoMeasureOrchestrator';
import { FrozenMeasureStrip } from '@/ui/display/FrozenMeasureStrip';

const MARKS = {
  ejectionStart: 0.08,
  ejectionEnd: 0.38,
  endSystole: 0.38,
  tricuspidOpen: 0.42,
  mitralOpen: 0.44,
  eEnd: 0.72,
  aStart: 0.8,
  aPeak: 0.86,
  aEnd: 0.99,
  hasAWave: true,
};

function cwCapture(scaleMps: number, baselineShiftMps = 0, invert = false): AcquiredStripCalibration {
  return {
    modality: 'cw',
    gateDepthCm: 10,
    depthCm: 16,
    frequencyMHz: 2.5,
    aliasing: false,
    color: DEFAULT_COLOR,
    spectral: { ...spectralDefaultsFor('cw'), scaleMps, baselineShiftMps, invert },
  };
}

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

describe('R36 Ola B — Clinical Doppler fidelity & ergonomics (HOCM TSVI, TR headroom, AR chips, pulmonary clicks)', () => {
  it('B1: skips impossible PW rescaling on aliased SAM stations and settles dynamic LVOT CW on beat 1 in both polarities', () => {
    // 1. Subaortic 4 m/s SAM exceeds conventional PW Nyquist ceiling (fits: false) -> do not waste a rescale beat
    assert.equal(shouldRescaleLvotPwStation({ currentFits: false, fits: false }), false);
    // 2. Mildly accelerated proximal LVOT that CAN fit conventional PW (fits: true) -> do rescale cleanly
    assert.equal(shouldRescaleLvotPwStation({ currentFits: false, fits: true }), true);
    // 3. Already fitting station or missing setup -> no rescale
    assert.equal(shouldRescaleLvotPwStation({ currentFits: true, fits: true }), false);
    assert.equal(shouldRescaleLvotPwStation(null), false);

    // 4. Polarity-aware LVOT dynamic CW start satisfies recommendStripScale('lvot-peak-velocity')
    //    AND adaptStripForMeasurement's 10% width / 8% baseline tolerance on beat 1 across 3.7-4.2 m/s
    const phases = Float32Array.from([0.10, 0.16, 0.22, 0.26, 0.30, 0.34, 0.52, 0.62, 0.85]);
    const times = Float64Array.from(phases, (_, i) => 1 + 0.05 * i);
    for (const invert of [false, true]) {
      const start = lvotDynamicCwStart(invert);
      assert.equal(start.scaleMps, LVOT_DYNAMIC_CW_START.scaleMps);
      assert.equal(start.baselineShiftMps, invert ? -LVOT_DYNAMIC_CW_START.baselineShiftMps : LVOT_DYNAMIC_CW_START.baselineShiftMps);
      for (const crestMps of [3.7, 3.85, 4.0, 4.2]) {
        const ranges = Float32Array.from({ length: 2 * phases.length }, (_, idx) => {
          const col = Math.floor(idx / 2);
          const isHigh = idx % 2 === 1;
          const sys = phases[col]! <= MARKS.ejectionEnd;
          if (sys) return isHigh ? 0.05 : -crestMps;
          return isHigh ? 0.8 : -0.05;
        });
        const rec = recommendStripScale(
          'lvot-peak-velocity',
          cwCapture(start.scaleMps, start.baselineShiftMps, invert),
          ranges,
          phases,
          times,
          MARKS,
        );
        assert.ok(rec);
        assert.equal(rec.currentFits, true, `invert=${invert} crest=${crestMps}: beat 1 must fit`);
        const widthDiff = Math.abs(rec.scaleMps - start.scaleMps);
        const shiftDiff = Math.abs(rec.baselineShiftMps - start.baselineShiftMps);
        assert.ok(
          widthDiff <= Math.max(0.006, 0.1 * rec.scaleMps),
          `invert=${invert} crest=${crestMps}: widthDiff ${widthDiff.toFixed(3)} exceeds 10% adaptStrip tolerance`,
        );
        assert.ok(
          shiftDiff <= Math.max(0.006, 0.08 * rec.scaleMps),
          `invert=${invert} crest=${crestMps}: shiftDiff ${shiftDiff.toFixed(3)} exceeds 8% adaptStrip tolerance`,
        );
      }
    }
  });

  it('B2: reserves opposite-side diastolic tricuspid inflow headroom in TR CW without breaking null-TR, parasternal polarity, AFib, or artifact capping', () => {
    const phases = Float32Array.from([
      0.10, 0.14, 0.18, 0.22, 0.26, 0.30, 0.34, // systole
      0.43, 0.50, 0.56, 0.64, 0.74, 0.84, 0.90, // diastole (includes tricuspidOpen 0.42..0.44)
    ]);
    const times = Float64Array.from(phases, (_, i) => 1 + 0.04 * i);
    const makeRanges = (sysPeak: number, diaPeak: number, towardProbe = false) =>
      Float32Array.from({ length: 2 * phases.length }, (_, idx) => {
        const col = Math.floor(idx / 2);
        const isHigh = idx % 2 === 1;
        const sys = phases[col]! <= MARKS.ejectionEnd;
        if (towardProbe) {
          if (sys) return isHigh ? sysPeak : -0.05;
          return isHigh ? 0.05 : -diaPeak;
        }
        if (sys) return isHigh ? 0.05 : -sysPeak;
        return isHigh ? diaPeak : -0.05;
      });

    // 1. No systolic TR signal (only diastolic inflow): MUST return null rather than collapsing CW onto diastole
    const noTrRec = recommendStripScale('tr-vmax', cwCapture(6.0, 0, false), makeRanges(0.04, 0.75), phases, times, MARKS);
    assert.equal(noTrRec, null, 'absent systolic TR must return null even when diastolic tricuspid inflow is present');

    // 2. All 4 polarity quadrants (apical away vs parasternal toward x invert false/true) + AFib (no A wave)
    for (const towardProbe of [false, true]) {
      for (const invert of [false, true]) {
        const ranges = makeRanges(3.79, 0.85, towardProbe);
        const rec = recommendStripScale('tr-vmax', cwCapture(6.0, 0, invert), ranges, phases, times, MARKS)!;
        assert.ok(rec);
        assert.equal(rec.fits, true);
        const trAbove = towardProbe !== invert;
        const trSideHeadroom = trAbove ? rec.scaleMps + rec.baselineShiftMps : rec.scaleMps - rec.baselineShiftMps;
        const inflowHeadroom = trAbove ? rec.scaleMps - rec.baselineShiftMps : rec.scaleMps + rec.baselineShiftMps;
        assert.ok(trSideHeadroom >= 4.7, `toward=${towardProbe} invert=${invert}: TR headroom ${trSideHeadroom.toFixed(2)}`);
        assert.ok(
          inflowHeadroom >= 1.05,
          `toward=${towardProbe} invert=${invert}: opposite tricuspid inflow headroom ${inflowHeadroom.toFixed(2)} must be >= 1.05 m/s`,
        );
        assert.ok(rec.scaleMps <= 3.15, `toward=${towardProbe} invert=${invert}: scale ${rec.scaleMps} must stay crisp`);

        // Learner's tight TR strip keeps currentFits=true
        const tightShift = trAbove ? 2.15 : -2.15;
        const checkTight = recommendStripScale('tr-vmax', cwCapture(2.75, tightShift, invert), ranges, phases, times, MARKS)!;
        assert.equal(checkTight.currentFits, true);

        // Artifactual high opposite diastolic spike (+2.8 m/s) is capped at 1.15 m/s
        const recSpiky = recommendStripScale(
          'tr-vmax',
          cwCapture(6.0, 0, invert),
          makeRanges(3.79, 2.8, towardProbe),
          phases,
          times,
          MARKS,
        )!;
        assert.ok(recSpiky.scaleMps <= 3.25);
      }
    }

    // 3. AFib (hasAWave: false, single E wave) still reserves opposite inflow headroom
    const afMarks = { ...MARKS, hasAWave: false };
    const afRec = recommendStripScale('tr-vmax', cwCapture(6.0, 0, false), makeRanges(3.5, 0.8), phases, times, afMarks)!;
    assert.ok(afRec.scaleMps + afRec.baselineShiftMps >= 1.0);
  });

  it('B3: suppresses clipped opposite-side CW chips in FrozenMeasureStrip safely across invert, 2D strips, exam mode, and non-apical views', () => {
    const arGate = {
      structure: Structure.Lvot,
      tissue: 0,
      flowPresent: true,
      flowAngleDeg: 14,
      lineStructures: [Structure.LvApex, Structure.LvCavity, Structure.Lvot, Structure.AorticValve, Structure.AorticRoot],
      phaseAngleDeg: { systole: 14, diastole: 12 },
    };
    const stripBase = {
      x: 0,
      y: 300,
      width: 800,
      height: 200,
      secondsPerColumn: 2 / 800,
      headColumn: 500,
      columns: 800,
      kind: 'spectral' as const,
      acquisitionId: 7,
      headTimeS: 10,
    };
    const makeTaken = (measurementId: string, topValue: number, bottomValue: number): Measurement =>
      ({
        id: `${measurementId}-7`,
        measurementId,
        frameId: 40,
        timeS: 9,
        geometry: [{ x: 100, y: 350 }],
        acquisition: { caseId: 'aortic-regurgitation-severe', sessionEpoch: 1 },
        captureStrip: { ...stripBase, topValue, bottomValue },
      }) as unknown as Measurement;

    // 1. AR-centered CW strip after measuring ar-vmax & ar-pht: FrozenMeasureStrip renders AR chips only (no clipped systolic AV/LVOT)
    for (const invert of [false, true]) {
      const topValue = invert ? 0.45 : 5.0;
      const bottomValue = invert ? -5.0 : -0.45;
      const takenList = [makeTaken('ar-vmax', topValue, bottomValue), makeTaken('ar-pht', topValue, bottomValue)];
      const hud = {
        frozen: true,
        frameId: 40,
        cineWindow: { startS: 8, endS: 10, frameS: 9 },
        strip: { ...stripBase, topValue, bottomValue },
        view: { bestViewId: 'a3c' },
        gate: arGate,
        acquisition: {
          caseId: 'aortic-regurgitation-severe',
          sessionEpoch: 1,
          modality: 'cw',
          spectral: { ...spectralDefaultsFor('cw'), invert },
        },
      } as unknown as SimOutput;
      const chips = frozenImageSpecs(takenList, hud, true, ['ar-vmax', 'ar-pht']).map((s) => s.id);
      assert.deepEqual(chips, ['ar-vmax', 'ar-pht']);

      staged(
        useSimStore,
        { mode: 'sandbox', frozen: true, modality: 'cw', caseId: 'aortic-regurgitation-severe', measurements: takenList },
        () =>
          staged(useHudStore, { hud }, () => {
            const html = renderToStaticMarkup(createElement(FrozenMeasureStrip));
            assert.match(html, /Vmax IAo/);
            assert.match(html, /PHT IAo/);
            assert.doesNotMatch(html, /VTI VAo|Vmax VAo|Vmax TSVI/);
          }),
      );
    }

    // 2. Non-spectral 2D frozen HUD with missing/non-finite strip bounds renders FrozenMeasureStrip without throwing
    const partial2dHud = {
      frozen: true,
      frameId: 12,
      cineWindow: { startS: 0, endS: 1, frameS: 0.5 },
      strip: { kind: null, topValue: undefined, bottomValue: undefined },
      view: { bestViewId: 'plax' },
      gate: null,
      acquisition: { caseId: 'normal-excellent-window', sessionEpoch: 1, modality: '2d' },
    } as unknown as SimOutput;
    staged(
      useSimStore,
      { mode: 'sandbox', frozen: true, modality: '2d', caseId: 'normal-excellent-window', measurements: [] },
      () =>
        staged(useHudStore, { hud: partial2dHud }, () => {
          const html = renderToStaticMarkup(createElement(FrozenMeasureStrip));
          assert.ok(html.length > 0);
        }),
    );

    // 3. AS-centered CW strip [-5.2, +0.6] omits clipped diastolic AR; NaN bounds fail closed; exam mode & non-apical stay untouched
    const asChips = contextualSpecs('a5c', 'cw', [], arGate, [], {
      showViewFeedback: true,
      stripRange: { topValue: 0.6, bottomValue: -5.2, invert: false },
    }).map((s) => s.id);
    assert.ok(!asChips.includes('ar-vmax') && !asChips.includes('ar-pht'));
    assert.ok(asChips.includes('av-vti') && asChips.includes('av-vmax'));

    const nanChips = contextualSpecs('a5c', 'cw', [], arGate, ['ar-vmax', 'ar-pht'], {
      showViewFeedback: true,
      stripRange: { topValue: Number.NaN, bottomValue: -5.2, invert: false },
    }).map((s) => s.id);
    assert.ok(nanChips.includes('ar-vmax'));

    const examChips = contextualSpecs('a3c', 'cw', [], arGate, ['ar-vmax', 'ar-pht'], {
      showViewFeedback: false,
      stripRange: { topValue: 0.45, bottomValue: -5.0, invert: false },
    });
    assert.ok(examChips.length > 0);

    const nonApicalChips = contextualSpecs('suprasternal-arch', 'cw', [], null, [], {
      showViewFeedback: true,
      stripRange: { topValue: 0.45, bottomValue: -5.0, invert: false },
    });
    assert.ok(Array.isArray(nonApicalChips));
  });

  it('B4: tempers thin pulmonary valve clicks and vertical click bleed at shifted RVOT PW top edge while preserving baseline ticks', () => {
    // 1. Pulmonary valve click weight at annulus is softer (~0.55x) than aortic valve click weight at annulus
    const ph = loadCaseById('pulmonary-hypertension-rv');
    const { heart, tables } = buildCaseModels(ph, REST_PATIENT);
    const A = heartAnchors(heart);
    const events = valveEventTimes(tables);
    const hpPv = computeHeartPose(heart, cycleStateAt(tables, events.pulmonary[0] / tables.rrS));
    const hpAv = computeHeartPose(heart, cycleStateAt(tables, events.aortic[0] / tables.rrS));
    const pvSig = valveClickSignal(
      heart,
      hpPv,
      tables,
      events.pulmonary[0],
      [A.rvotB.x + hpPv.swingX, A.rvotB.y, A.rvotB.z + hpPv.pvZ],
      A.paDir,
    );
    const avSig = valveClickSignal(
      heart,
      hpAv,
      tables,
      events.aortic[0],
      [A.avCenter.x + hpAv.swingX, A.avCenter.y, A.avCenter.z],
      A.avAxis,
    );
    assert.ok(pvSig.weight > 0.35 && pvSig.weight < 0.7, `expected tempered pulmonary click weight in (0.35, 0.7), got ${pvSig.weight.toFixed(3)}`);
    assert.ok(pvSig.weight < avSig.weight * 0.75, `pulmonary click (${pvSig.weight.toFixed(3)}) must be softer than aortic (${avSig.weight.toFixed(3)})`);

    // 2. Shifted RVOT PW display [-77, +13] cm/s averaged over a ±2 bin window (independent of single-bin speckle hash)
    const sRvot = { ...spectralDefaultsFor('pw'), scaleMps: 0.45, baselineShiftMps: -0.32, wallFilterMps: 0.06 };
    const vMax = sRvot.baselineShiftMps + sRvot.scaleMps; // +0.13 m/s
    const span = 2 * sRvot.scaleMps;
    const binAt = (vMps: number) =>
      Math.max(0, Math.min(SPECTRAL_BINS - 1, Math.round(((vMax - vMps) / span) * SPECTRAL_BINS - 0.5)));
    const meanBand = (arr: Float32Array, vMps: number, half = 2) => {
      const c = binAt(vMps);
      let s = 0,
        n = 0;
      for (let b = Math.max(0, c - half); b <= Math.min(SPECTRAL_BINS - 1, c + half); b++) {
        s += arr[b]!;
        n++;
      }
      return s / Math.max(1, n);
    };
    const dummy = new Float32Array(SPECTRAL_BINS);
    const openDisp = new Float32Array(SPECTRAL_BINS);
    const closeDisp = new Float32Array(SPECTRAL_BINS);
    buildSpectralColumn([], sRvot, 10, 42, true, dummy, 2.5, 0.72, pvSig.weight, openDisp, 0.12, -0.9);
    buildSpectralColumn([], sRvot, 10, 42, true, dummy, 2.5, 0.72, pvSig.weight, closeDisp, 0.35, +0.9);

    const openTop = meanBand(openDisp, 0.12);
    const closeTop = meanBand(closeDisp, 0.12);
    const openBase = meanBand(openDisp, -0.09);
    const closeBase = meanBand(closeDisp, 0.08);
    assert.ok(openTop < 0.08, `opposite-polarity RVOT opening click near +12 cm/s must vanish (< 0.08), got ${openTop.toFixed(3)}`);
    assert.ok(closeTop < 0.36, `tempered RVOT closing click near +12 cm/s must fade cleanly (< 0.36), got ${closeTop.toFixed(3)}`);
    assert.ok(openBase > 0.35, `opening click stays crisp near baseline -9 cm/s (${openBase.toFixed(3)})`);
    assert.ok(closeBase > 0.35, `closing click stays crisp near baseline +8 cm/s (${closeBase.toFixed(3)})`);
  });
});
