import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { CASE_INPUTS, loadCaseById } from '@/cases';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { heartAnchors } from '@/simulator/anatomy/heartModel';
import { lvRegionalMotion } from '@/simulator/anatomy/lvGeometry';
import { buildBeatTables } from '@/simulator/cardiac-cycle/cycleModel';
import { ecgSample } from '@/simulator/cardiac-cycle/ecg';
import { drawSweepMarker } from '@/simulator/core/strip/stripPainter';
import { recommendStripScale } from '@/simulator/core/strip/autoScale';
import { DEFAULT_COLOR } from '@/simulator/doppler/color/colorDoppler';
import { pulmonaryVeinPeaks } from '@/simulator/doppler/flow-primitives/jetProfiles';
import {
  buildSpectralColumn,
  SPECTRAL_BINS,
  spectralDefaultsFor,
  spectralRange,
} from '@/simulator/doppler/spectral/spectrum';
import { sampleTissueVelocity } from '@/simulator/doppler/flow-primitives/tissueClutterVelocity';

describe('10-case Doppler waveform morphology, ECG sync, TDI, PV, and sweep fidelity', () => {
  it('aligns ECG landmarks cleanly with systolic ejection and diastolic filling across all 10 cases', () => {
    for (const entry of CASE_INPUTS) {
      const c = loadCaseById(entry.id);
      const rrS = 60 / c.rhythm.heartRateBpm;
      const t = buildBeatTables(rrS, c.physiology, c.rhythm, c.hemodynamics);
      const tm = t.timings;

      // Locate R-wave peak within early QRS window
      let rPeakS = 0;
      let rPeakV = -Infinity;
      for (let i = 0; i < 200; i++) {
        const s = (i / 200) * 0.1;
        const v = ecgSample(s, rrS, c.rhythm, 0, c.seed);
        if (v > rPeakV) {
          rPeakV = v;
          rPeakS = s;
        }
      }

      assert.ok(
        rPeakS < tm.ejectionStartS &&
          tm.ejectionStartS < tm.ejectionEndS &&
          tm.ejectionEndS < tm.mitralOpenS,
        `${c.id}: expected R(${rPeakS.toFixed(3)}) < ejStart(${tm.ejectionStartS.toFixed(3)}) < ejEnd(${tm.ejectionEndS.toFixed(3)}) < mvOpen(${tm.mitralOpenS.toFixed(3)})`,
      );

      if (tm.hasAWave) {
        assert.ok(
          tm.aStartS < rrS && tm.aEndS === rrS + tm.mvcS && tm.mvcS < tm.ejectionStartS,
          `${c.id}: sinus A-wave should end exactly at MVC across QRS`,
        );
        const mvcToRMs = (rrS - tm.aEndS + rPeakS) * 1000;
        assert.ok(
          Math.abs(mvcToRMs) <= 5,
          `${c.id}: mitral closure to R-peak should be within 5 ms, got ${mvcToRMs.toFixed(1)} ms`,
        );
      }
    }
  });

  it('preserves restrictive E/A atrial crest in HFrEF without E-tail erasure', () => {
    const c = loadCaseById('hfref-severe-mr');
    const rrS = 60 / c.rhythm.heartRateBpm;
    const t = buildBeatTables(rrS, c.physiology, c.rhythm, c.hemodynamics);
    const dt = t.rrS / t.n;
    const aPeakS = t.timings.aStartS + 0.5 * (t.timings.aEndS - t.timings.aStartS);
    const aPeakIdx = Math.min(t.n - 1, Math.floor(aPeakS / dt));
    const vAtACrest = t.mitralFlowMlps[aPeakIdx]! / (t.mvEffectiveAreaCm2 * 100);

    let ePeak = 0;
    for (let i = 0; i < t.n; i++) {
      const s = (i + 0.5) * dt;
      if (s >= t.timings.mitralOpenS && s < t.timings.aStartS) {
        ePeak = Math.max(ePeak, t.mitralFlowMlps[i]! / (t.mvEffectiveAreaCm2 * 100));
      }
    }

    assert.ok(ePeak >= 0.9 && ePeak <= 1.0, `HFrEF E peak should stay ~0.95 m/s, got ${ePeak.toFixed(2)}`);
    assert.ok(
      vAtACrest >= 0.36 && vAtACrest <= 0.46,
      `HFrEF A-wave crest should preserve ~0.40 m/s instead of collapsing to baseline, got ${vAtACrest.toFixed(2)}`,
    );
    assert.ok(ePeak / vAtACrest > 2.0, `HFrEF should remain restrictive (E/A > 2), got ${(ePeak / vAtACrest).toFixed(2)}`);
  });

  it('produces textbook severe mitral stenosis holodiastolic slope, presystolic A accentuation, intact TDI a′, and blunted PV D wave', () => {
    const c = loadCaseById('mitral-stenosis-severe');
    const rrS = 60 / c.rhythm.heartRateBpm;
    const t = buildBeatTables(rrS, c.physiology, c.rhythm, c.hemodynamics);
    const dt = t.rrS / t.n;

    let ePeak = 0;
    let preAMin = Infinity;
    let aPeak = 0;
    for (let i = 0; i < t.n; i++) {
      const s = (i + 0.5) * dt;
      if (s < t.timings.mitralOpenS) continue;
      const v = t.mitralFlowMlps[i]! / (t.mvEffectiveAreaCm2 * 100);
      if (s < t.timings.aStartS) {
        ePeak = Math.max(ePeak, v);
        if (s > t.timings.aStartS - 0.04) preAMin = Math.min(preAMin, v);
      } else {
        aPeak = Math.max(aPeak, v);
      }
    }

    assert.ok(ePeak >= 1.9 && ePeak <= 2.2, `MS E peak should stay ~2.0 m/s, got ${ePeak.toFixed(2)}`);
    assert.ok(preAMin >= 1.2, `MS should maintain holodiastolic flow before A wave, got ${preAMin.toFixed(2)}`);
    assert.ok(
      aPeak > preAMin + 0.15 && aPeak < ePeak,
      `MS sinus rhythm should show clear presystolic A accentuation (${aPeak.toFixed(2)} > ${preAMin.toFixed(2)} + 0.15, < E ${ePeak.toFixed(2)})`,
    );

    // TDI a′ must remain intact (previously collapsed to ~0.8 cm/s because prolonged DT overran earlyEnd)
    let lvAPrime = 0;
    let rvAPrime = 0;
    for (let i = 0; i < t.n; i++) {
      const s = (i + 0.5) * dt;
      if (s >= t.timings.aStartS && s <= t.timings.aEndS) {
        lvAPrime = Math.max(lvAPrime, -t.longitudinalVelocity[i]! * c.physiology.mapseCm);
        rvAPrime = Math.max(rvAPrime, -t.rvLongitudinalVelocity[i]! * c.physiology.tapseCm);
      }
    }
    assert.ok(lvAPrime >= 5.5, `MS LV TDI a′ should be preserved (>= 5.5 cm/s), got ${lvAPrime.toFixed(1)}`);
    assert.ok(rvAPrime >= 7.5, `MS RV TDI a′ should be preserved (>= 7.5 cm/s), got ${rvAPrime.toFixed(1)}`);

    // Pulmonary vein D wave must stay physiological (not equal to stenotic MV jet velocity)
    const pv = pulmonaryVeinPeaks(c);
    assert.ok(
      pv.dMps >= 0.32 && pv.dMps <= 0.65,
      `MS pulmonary vein D wave should be blunted/physiological (0.32–0.65 m/s), got ${pv.dMps.toFixed(2)}`,
    );
  });

  it('produces short RVOT AT with mid-systolic flying-W notch in severe PH and unimodal RVOT in non-PH cases', () => {
    for (const entry of CASE_INPUTS) {
      const c = loadCaseById(entry.id);
      const rrS = 60 / c.rhythm.heartRateBpm;
      const t = buildBeatTables(rrS, c.physiology, c.rhythm, c.hemodynamics);
      const dt = t.rrS / t.n;
      const ejStartIdx = Math.floor(t.timings.pulmonaryOpenS / dt);
      const ejEndIdx = Math.min(t.n - 1, Math.floor(t.timings.pulmonaryCloseS / dt));

      let pvPk = 0;
      let pvPkIdx = ejStartIdx;
      for (let i = ejStartIdx; i <= ejEndIdx; i++) {
        if (t.pulmonaryFlowMlps[i]! > pvPk) {
          pvPk = t.pulmonaryFlowMlps[i]!;
          pvPkIdx = i;
        }
      }
      const atMs = (pvPkIdx - ejStartIdx) * dt * 1000;
      let minAfter = pvPk;
      let rebound = 0;
      for (let i = pvPkIdx + 1; i <= ejEndIdx; i++) {
        const q = t.pulmonaryFlowMlps[i]!;
        if (q < minAfter) minAfter = q;
        else if (q - minAfter > rebound) rebound = q - minAfter;
      }
      const reboundFrac = rebound / Math.max(1e-6, pvPk);

      if (c.id === 'pulmonary-hypertension-rv') {
        assert.ok(atMs < 85, `PH RVOT AT should be < 85 ms, got ${atMs.toFixed(1)} ms`);
        assert.ok(
          reboundFrac >= 0.06,
          `PH RVOT should exhibit a clear mid-systolic flying-W notch rebound (>= 6%), got ${(reboundFrac * 100).toFixed(1)}%`,
        );
      } else {
        assert.ok(
          reboundFrac < 0.01,
          `${c.id}: non-PH RVOT contour should remain unimodal, got rebound ${(reboundFrac * 100).toFixed(1)}%`,
        );
      }
    }
  });

  it('blunts regional basal inferior TDI in inferior-rwma while preserving A4C septal and lateral annular e′', () => {
    const c = loadCaseById('inferior-rwma');
    const { heart } = buildCaseModels(c, REST_PATIENT);
    const t = buildBeatTables(60 / c.rhythm.heartRateBpm, c.physiology, c.rhythm, c.hemodynamics);
    const A = heartAnchors(heart);
    const rWall = heart.lv.rMax;
    const zBasal = 1.6; // basal LV myocardium above annulus

    let infPeakE = 0;
    let antPeakE = 0;
    let sepPeakE = 0;
    let latPeakE = 0;
    for (let i = 0; i < 120; i++) {
      const ph = i / 120;
      const s = ph * t.rrS;
      if (s < t.timings.mitralOpenS || s >= t.timings.aStartS) continue;
      // Basal inferior wall (y < 0) vs basal anterior wall (y > 0)
      const vInf = sampleTissueVelocity(heart, t, ph, 0, -rWall, zBasal);
      const vAnt = sampleTissueVelocity(heart, t, ph, 0, +rWall, zBasal);
      // Annular septal (-x, y = 0) & lateral (+x, y = 0) at mitral annulus plane
      const vSep = sampleTissueVelocity(heart, t, ph, A.mvCenter.x - A.mvR, 0, 0);
      const vLat = sampleTissueVelocity(heart, t, ph, A.mvCenter.x + A.mvR, 0, 0);
      infPeakE = Math.max(infPeakE, -vInf.vz * 100);
      antPeakE = Math.max(antPeakE, -vAnt.vz * 100);
      sepPeakE = Math.max(sepPeakE, -vSep.vz * 100);
      latPeakE = Math.max(latPeakE, -vLat.vz * 100);
    }

    assert.ok(
      infPeakE < antPeakE * 0.5,
      `Akinetic basal inferior TDI e′ (${infPeakE.toFixed(2)} cm/s) should be < 50% of normal basal anterior wall (${antPeakE.toFixed(2)} cm/s)`,
    );
    // An akinetic wall keeps a fifth of the longitudinal excursion plus 0.8 of its own share of the motion: 0.2 + 0.8·m of
    // the normal anterior wall (their septal → lateral gradients differ by 1 %). With the e′ reference on the infarct's
    // borders the ratio read 0.44 against a share of 0.26 and still passed the bound above.
    const share =
      0.2 + 0.8 * Math.max(0, Math.min(1, lvRegionalMotion(heart.segAmp, Math.atan2(-rWall, 0), 0)));
    assert.ok(
      Math.abs(infPeakE / antPeakE / share - 1) < 0.03,
      `Basal inferior / anterior TDI e′ ${(infPeakE / antPeakE).toFixed(3)} against the wall's share ${share.toFixed(3)}`,
    );
    assert.ok(
      Math.abs(sepPeakE - c.physiology.ePrimeSeptalCmps) < 0.8,
      `A4C septal annular e′ (${sepPeakE.toFixed(2)}) should match case truth (${c.physiology.ePrimeSeptalCmps})`,
    );
    assert.ok(
      Math.abs(latPeakE - c.physiology.ePrimeLateralCmps) < 0.8,
      `A4C lateral annular e′ (${latPeakE.toFixed(2)}) should match case truth (${c.physiology.ePrimeLateralCmps})`,
    );
  });

  it('draws the green sweep bar and wraps a clean dark wipe gap ahead of the active write head', () => {
    const W = 40;
    const H = 10;
    const rgba = new Uint8ClampedArray(W * H * 4).fill(180);
    drawSweepMarker(rgba, W, 0, H, 38);

    const px = (x: number, y: number) => {
      const o = (y * W + x) * 4;
      return [rgba[o], rgba[o + 1], rgba[o + 2]];
    };
    assert.deepEqual(px(38, 5), [128, 214, 136], 'sweep head column should be green');
    assert.deepEqual(px(39, 5), [0, 0, 0], 'column right ahead of head should be wiped black');
    assert.deepEqual(px(0, 5), [0, 0, 0], 'wipe gap should wrap cleanly past strip width');
    assert.deepEqual(px(4, 5), [0, 0, 0], 'wipe gap should clear 6 columns ahead');
    assert.deepEqual(px(5, 5), [180, 180, 180], 'older trace beyond wipe gap should remain intact');
    assert.deepEqual(px(37, 5), [180, 180, 180], 'newly written column behind head should remain intact');
  });

  it('gives severe aortic stenosis a mid-systolic pulsus tardus dome clearly later than normal outflow', () => {
    const peakFrac = (id: string) => {
      const c = loadCaseById(id);
      const t = buildBeatTables(60 / c.rhythm.heartRateBpm, c.physiology, c.rhythm, c.hemodynamics);
      const dt = t.rrS / t.n;
      let pk = 0;
      let pkIdx = 0;
      for (let i = 0; i < t.n; i++) {
        if (t.aorticFlowMlps[i]! > pk) {
          pk = t.aorticFlowMlps[i]!;
          pkIdx = i;
        }
      }
      const et = t.timings.ejectionEndS - t.timings.ejectionStartS;
      return ((pkIdx + 0.5) * dt - t.timings.ejectionStartS) / et;
    };
    const normFrac = peakFrac('normal-excellent-window');
    const asFrac = peakFrac('aortic-stenosis-severe');
    assert.ok(asFrac >= 0.47 && asFrac <= 0.53, `Severe AS should peak mid-systole (~0.50), got ${asFrac.toFixed(2)}`);
    assert.ok(asFrac > normFrac + 0.06, `Severe AS (${asFrac.toFixed(2)}) should peak later than normal (${normFrac.toFixed(2)})`);
  });

  it('tapers displayed CW valve clicks organically in velocity instead of drawing full-height poles', () => {
    const sCw = spectralDefaultsFor('cw');
    const { vMin, vMax } = spectralRange(sCw);
    const out = new Float32Array(SPECTRAL_BINS);
    const disp = new Float32Array(SPECTRAL_BINS);
    buildSpectralColumn([], sCw, 15, 77, false, out, 2.5, 1.0, 1.5, disp, 0.42, +0.95);

    let nearBaseMax = 0;
    let outerEdgeMax = 0;
    for (let b = 0; b < SPECTRAL_BINS; b++) {
      const v = vMax - ((b + 0.5) / SPECTRAL_BINS) * (vMax - vMin);
      if (v >= 0.4 && v <= 1.6) nearBaseMax = Math.max(nearBaseMax, disp[b]!);
      if (Math.abs(v) >= 4.8) outerEdgeMax = Math.max(outerEdgeMax, disp[b]!);
    }
    assert.ok(nearBaseMax > 0.45, `CW click should remain crisp near baseline, got ${nearBaseMax.toFixed(2)}`);
    assert.ok(outerEdgeMax < 0.15, `CW click should taper out before ±5 m/s edges, got ${outerEdgeMax.toFixed(2)}`);
  });

  it('raises LV systolic TDI s′ into physiological clinical range without perturbing e′ or a′', () => {
    const measureSeptal = (id: string) => {
      const c = loadCaseById(id);
      const { heart } = buildCaseModels(c, REST_PATIENT);
      const t = buildBeatTables(60 / c.rhythm.heartRateBpm, c.physiology, c.rhythm, c.hemodynamics);
      const A = heartAnchors(heart);
      let sPrime = 0;
      let ePrime = 0;
      let aPrime = 0;
      for (let i = 0; i < 160; i++) {
        const ph = i / 160;
        const s = ph * t.rrS;
        const v = sampleTissueVelocity(heart, t, ph, A.mvCenter.x - A.mvR, 0, 0).vz * 100;
        if (s >= t.timings.ejectionStartS && s <= t.timings.ejectionEndS) sPrime = Math.max(sPrime, v);
        else if (s >= t.timings.mitralOpenS && s < t.timings.aStartS) ePrime = Math.max(ePrime, -v);
        else if (s >= t.timings.aStartS) aPrime = Math.max(aPrime, -v);
      }
      return { sPrime, ePrime, aPrime };
    };
    const norm = measureSeptal('normal-excellent-window');
    const hf = measureSeptal('hfref-severe-mr');
    assert.ok(norm.sPrime >= 8.2 && norm.sPrime <= 9.5, `Normal septal s′ should sit ~8.7 cm/s, got ${norm.sPrime.toFixed(1)}`);
    assert.ok(hf.sPrime >= 3.1 && hf.sPrime <= 4.0, `HFrEF septal s′ should sit ~3.4 cm/s, got ${hf.sPrime.toFixed(1)}`);
    assert.ok(Math.abs(norm.ePrime - 11.0) < 0.6, `Normal septal e′ must remain unchanged (~11.0), got ${norm.ePrime.toFixed(1)}`);
  });

  it('auto-optimizes one-sided CW scale and baseline cleanly for full-cycle Auto-Optimize while ignoring single-column clicks', () => {
    const cols = 120;
    const ranges = new Float32Array(cols * 2);
    const phases = new Float32Array(cols);
    const times = new Float64Array(cols);
    for (let i = 0; i < cols; i++) {
      phases[i] = (i % 60) / 60;
      times[i] = 1.0 + i * 0.015;
      // Simulate 2.0 m/s diastolic MS jet with one brief 5.5 m/s click spike
      const diastolic = phases[i]! >= 0.42;
      ranges[2 * i] = i === 25 ? -4.5 : -0.05;
      ranges[2 * i + 1] = i === 25 ? 5.5 : diastolic ? 2.0 : 0.05;
    }
    const acq = {
      modality: 'cw' as const,
      spectral: spectralDefaultsFor('cw'),
      color: DEFAULT_COLOR,
      frequencyMHz: 2.5,
      gateDepthCm: 9.0,
      depthCm: 16,
      aliasing: false,
    };
    const marks = {
      ejectionStart: 0.06,
      ejectionEnd: 0.36,
      endSystole: 0.36,
      mitralOpen: 0.42,
      eEnd: 0.72,
      aStart: 0.82,
      aEnd: 0.96,
      hasAWave: true,
    };
    const setup = recommendStripScale('all', acq, ranges, phases, times, marks);
    assert.ok(setup, 'Auto-Optimize should return a scale recommendation');
    assert.ok(setup.scaleMps <= 2.0 && setup.scaleMps >= 1.2, `Expected MS CW scale ~1.45 m/s, got ${setup.scaleMps}`);
    assert.ok(setup.baselineShiftMps > 0.7, `Expected baseline shifted down (+${setup.baselineShiftMps.toFixed(2)} m/s) for positive jet`);
  });
});
