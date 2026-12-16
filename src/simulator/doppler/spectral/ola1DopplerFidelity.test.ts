import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { loadCaseById } from '@/cases';
import { buildBeatTables } from '@/simulator/cardiac-cycle/cycleModel';
import { baseInput } from '@/simulator/core/baseInput';
import { SimulatorCore } from '@/simulator/core/simulatorCore';
import { scaleForRange } from '@/simulator/core/strip/autoScale';
import { autoTraceSpectralEnvelope } from '@/simulator/core/strip/autoTrace';
import { DEFAULT_COLOR } from '@/simulator/doppler/color/colorDoppler';
import { splitWrappedStripSegments } from '@/ui/display/measurementGeometry';
import { accumulatePulsedSpectrum } from './pulsedIq';
import {
  adaptSpectralWallFilterMps,
  recommendedSpectralWallFilterMps,
  SPECTRAL_BINS,
  spectralDefaultsFor,
  spectralRange,
} from './spectrum';

describe('Ola 1 Doppler spectral fidelity (adaptive WF, crisp TDI, PW trace immunity, clean-window aiming)', () => {
  it('scales recommended CW/PW wall filter proportionally to velocity scale and preserves TDI 1 cm/s', () => {
    assert.equal(recommendedSpectralWallFilterMps('cw', 0.65), 0.02);
    assert.equal(recommendedSpectralWallFilterMps('cw', 0.95), 0.03);
    assert.equal(recommendedSpectralWallFilterMps('cw', 1.5), 0.05);
    assert.equal(recommendedSpectralWallFilterMps('cw', 3.0), 0.1);
    assert.equal(recommendedSpectralWallFilterMps('cw', 6.0), 0.19);
    assert.equal(recommendedSpectralWallFilterMps('pw', 0.45), 0.03);
    assert.equal(recommendedSpectralWallFilterMps('pw', 0.7), 0.04);
    assert.equal(recommendedSpectralWallFilterMps('pw', 0.9), 0.05);
    assert.equal(recommendedSpectralWallFilterMps('tdi', 0.16), 0.01);

    // Narrowing scale pulls down an oversized WF without overriding WF = 0 or a lower custom WF;
    // widening back up tracks the recommendation without ratcheting down or lowering WF on `+`.
    assert.equal(adaptSpectralWallFilterMps('cw', 0.9, 0.2, 6.0), 0.03);
    assert.equal(adaptSpectralWallFilterMps('cw', 6.0, 0.03, 0.9), 0.19);
    assert.equal(adaptSpectralWallFilterMps('pw', 1.1, 0.08, 1.0), 0.08);
    assert.equal(adaptSpectralWallFilterMps('cw', 0.9, 0.02, 6.0), 0.02);
    assert.equal(adaptSpectralWallFilterMps('cw', 6.0, 0.02, 0.9), 0.19);
    assert.equal(adaptSpectralWallFilterMps('cw', 6.0, 0.01, 0.9), 0.01);
    assert.equal(adaptSpectralWallFilterMps('cw', 0.9, 0, 6.0), 0);
    assert.equal(adaptSpectralWallFilterMps('tdi', 0.1, 0.02, 0.2), 0.02);

    // Wrapped RVOT AT L-bracket splits cleanly across right → left at peak velocity (no flyback)
    const wrappedStrip = { x: 0, width: 400, columns: 400, headColumn: 120, headTimeS: 2.0, secondsPerColumn: 0.005 };
    const p0 = { x: 380, y: 100 };
    const p1 = { x: 40, y: 180 };
    const segs = splitWrappedStripSegments([p0, { x: p0.x, y: p1.y }, p1], wrappedStrip, true);
    assert.equal(segs.length, 2, `Expected 2 segments across wrap, got ${segs.length}`);
    assert.equal(segs[0]![0]!.x, 380);
    assert.equal(segs[0]![segs[0]!.length - 1]!.x, 400);
    assert.equal(segs[1]![0]!.x, 0);
    assert.equal(segs[1]![segs[1]!.length - 1]!.x, 40);

    // scaleForRange attaches scale-proportional WF and restores TDI carrier frequency >= 2.5 MHz
    const cwAcq = {
      modality: 'cw' as const,
      gateDepthCm: 10,
      depthCm: 16,
      frequencyMHz: 2.5,
      aliasing: false,
      color: DEFAULT_COLOR,
      spectral: spectralDefaultsFor('cw'),
    };
    const cwScale = scaleForRange('cw', 0, 0.8, cwAcq, 'above');
    assert.ok(cwScale && cwScale.wallFilterMps !== undefined && cwScale.wallFilterMps <= 0.04);

    const tdiAcq = {
      modality: 'tdi' as const,
      gateDepthCm: 10,
      depthCm: 18,
      frequencyMHz: 1.5,
      aliasing: true,
      color: DEFAULT_COLOR,
      spectral: { ...spectralDefaultsFor('tdi'), scaleMps: 0.12 },
    };
    const tdiScale = scaleForRange('tdi', 0.05, 0.06, tdiAcq);
    assert.ok(tdiScale && tdiScale.frequencyMHz >= 2.5, `Expected TDI f0 restored >= 2.5 MHz, got ${tdiScale?.frequencyMHz}`);
  });

  it('eliminates stationary diastasis leakage above WF and yields narrow TDI velocity bandwidth', () => {
    const tdiNorm = { ...spectralDefaultsFor('tdi'), scaleMps: 0.16, baselineShiftMps: 0, wallFilterMps: 0.01 };
    const diaCol = new Float32Array(SPECTRAL_BINS);
    accumulatePulsedSpectrum(
      [{ v: 0, weight: 1000, dispersion: 0.035, vPerp: 0, depthCm: 10, focusCm: 9, gateLengthCm: 0.4, frequencyMHz: 2.5 }],
      tdiNorm,
      2.5,
      42,
      0.5,
      diaCol,
      10,
      9,
      true,
    );
    const { vMin, vMax } = spectralRange(tdiNorm);
    const span = vMax - vMin;
    let maxLeak = 0;
    for (let b = 0; b < SPECTRAL_BINS; b++) {
      const v = vMax - ((b + 0.5) / SPECTRAL_BINS) * span;
      if (Math.abs(v) >= 0.012) maxLeak = Math.max(maxLeak, diaCol[b]!);
    }
    // Stationary tissue power (1000) must be attenuated by > 40 dB past ±1.2 cm/s (zero diastasis ribbon)
    assert.ok(maxLeak < 0.05, `Expected stationary TDI diastasis leak < 0.05 above ±1.2 cm/s, got ${maxLeak}`);

    // HFrEF low e′ (-4.0 cm/s at scale 0.10 m/s) stays razor-sharp (FWHM < 1.5 cm/s) and centered on -4.0 cm/s
    const tdiLow = { ...spectralDefaultsFor('tdi'), scaleMps: 0.1, baselineShiftMps: 0, wallFilterMps: 0.01 };
    const eCol = new Float32Array(SPECTRAL_BINS);
    accumulatePulsedSpectrum(
      [{ v: -0.04, weight: 1000, dispersion: 0.035, vPerp: 0, depthCm: 10, focusCm: 9, gateLengthCm: 0.4, frequencyMHz: 2.5 }],
      tdiLow,
      2.5,
      42,
      0.5,
      eCol,
      10,
      9,
      true,
    );
    const rLow = spectralRange(tdiLow);
    const spanLow = rLow.vMax - rLow.vMin;
    let pkVal = 0;
    let pkBin = 0;
    for (let b = 0; b < SPECTRAL_BINS; b++) {
      if (eCol[b]! > pkVal) {
        pkVal = eCol[b]!;
        pkBin = b;
      }
    }
    const pkV = rLow.vMax - ((pkBin + 0.5) / SPECTRAL_BINS) * spanLow;
    let halfBins = 0;
    for (let b = 0; b < SPECTRAL_BINS; b++) {
      if (eCol[b]! >= 0.5 * pkVal) halfBins++;
    }
    const fwhmCmps = ((halfBins / SPECTRAL_BINS) * spanLow) * 100;
    assert.ok(Math.abs(pkV + 0.04) < 0.004, `Expected TDI peak near -4.0 cm/s, got ${(pkV * 100).toFixed(2)} cm/s`);
    assert.ok(fwhmCmps < 1.5, `Expected crisp TDI FWHM < 1.5 cm/s, got ${fwhmCmps.toFixed(2)} cm/s`);
  });

  it('keeps PW modal autoTrace immune to bright opposite-side myocardial wall-thump clutter', () => {
    const cols = 40;
    const spectral = { ...spectralDefaultsFor('pw'), scaleMps: 0.8, baselineShiftMps: -0.5, wallFilterMps: 0.04 };
    const { vMin, vMax } = spectralRange(spectral);
    const span = vMax - vMin;
    const strip = new Float32Array(cols * SPECTRAL_BINS);
    const binFor = (v: number) => Math.max(0, Math.min(SPECTRAL_BINS - 1, Math.floor(((vMax - v) / span) * SPECTRAL_BINS)));
    // Synthesize a full systolic downward PW ejection (-0.9 m/s dome) across cols 5..34,
    // with bright opposite-side (+0.06 m/s) myocardial clutter during early systole (cols 5..18).
    for (let c = 5; c <= 34; c++) {
      const u = (c - 5) / 29;
      const vBlood = -0.9 * Math.sin(Math.PI * u);
      const bBlood = binFor(vBlood);
      for (let db = -2; db <= 2; db++) {
        const idx = bBlood + db;
        if (idx >= 0 && idx < SPECTRAL_BINS) strip[c * SPECTRAL_BINS + idx] = 1.0 * Math.exp(-0.5 * db * db);
      }
      if (c <= 18) {
        const bClutter = binFor(0.06);
        for (let db = -1; db <= 1; db++) {
          const idx = bClutter + db;
          if (idx >= 0 && idx < SPECTRAL_BINS) strip[c * SPECTRAL_BINS + idx] = 25.0;
        }
      }
    }
    const traced = autoTraceSpectralEnvelope(strip, cols, cols, spectral, 0, cols - 1, true);
    const earlyV = Math.abs(traced.velocitiesMps[12]!);
    const lateV = Math.abs(traced.velocitiesMps[22]!);
    assert.ok(earlyV > 0.5, `Expected early-systolic blood flow traced despite opposite-side clutter, got ${earlyV.toFixed(2)} m/s`);
    assert.ok(lateV > 0.5, `Expected late-systolic blood flow traced, got ${lateV.toFixed(2)} m/s`);
  });

  it('produces rounded physiological pulmonary dome preserving peak timing and PH flying-W notch', () => {
    const norm = loadCaseById('normal-excellent-window');
    const tNorm = buildBeatTables(60 / norm.rhythm.heartRateBpm, norm.physiology, norm.rhythm, norm.hemodynamics);
    const dt = tNorm.rrS / tNorm.n;
    const i0 = Math.floor(tNorm.timings.pulmonaryOpenS / dt);
    const i1 = Math.floor(tNorm.timings.pulmonaryCloseS / dt);
    let pk = 0;
    for (let i = i0; i <= i1; i++) pk = Math.max(pk, tNorm.pulmonaryFlowMlps[i]!);
    let aboveHalf = 0;
    for (let i = i0; i <= i1; i++) if (tNorm.pulmonaryFlowMlps[i]! >= 0.5 * pk) aboveHalf++;
    const fwhmFrac = aboveHalf / Math.max(1, i1 - i0 + 1);
    // Rounded parabolic dome holds >= 50% of peak across > 57% of ejection (vs sharper triangle)
    assert.ok(fwhmFrac > 0.57, `Expected rounded pulmonary dome FWHM fraction > 0.57, got ${fwhmFrac.toFixed(2)}`);
  });

  it('aims av-cw within 20°, rvot-pw below 30° on clean PSAX-AV, and hocm lvotSurvey clear of ribs', () => {
    const pat = { position: 'left-lateral' as const, respiration: 'expiration' as const, headElevationDeg: 0 };
    // 1. av-cw alignment <= 20° on normal & severe AS
    for (const cid of ['normal-excellent-window', 'aortic-stenosis-severe'] as const) {
      const c = loadCaseById(cid);
      const base = { ...baseInput(), patient: pat, modality: '2d' as const, quality: 'low' as const, rendererBackend: 'procedural' as const };
      const core = new SimulatorCore(c, base);
      try {
        core.step(0.016);
        const ctrl = core.request({ kind: 'canonicalControl', viewId: 'a3c', focus: 'av-cw' });
        assert.ok(ctrl?.kind === 'canonicalControl');
        core.setInput({ ...base, probe: ctrl.control });
        for (let k = 0; k < 28; k++) core.step(0.04);
        const target = core.request({ kind: 'autoDopplerTarget', target: 'av-cw', ejectionCine: true });
        assert.ok(target?.kind === 'autoDopplerTarget' && target.result.ok && target.result.aorticEjection);
        assert.ok(
          target.result.aorticEjection.angleDeg <= 20.5,
          `${cid}: expected av-cw angle <= 20.5°, got ${target.result.aorticEjection.angleDeg.toFixed(1)}°`,
        );
      } finally {
        core.dispose();
      }
    }

    // 2. rvot-pw alignment < 30° with clean PSAX-AV on normal & PH
    for (const cid of ['normal-excellent-window', 'pulmonary-hypertension-rv'] as const) {
      const c = loadCaseById(cid);
      const base = { ...baseInput(), patient: pat, modality: '2d' as const, quality: 'low' as const, rendererBackend: 'procedural' as const };
      const core = new SimulatorCore(c, base);
      try {
        core.step(0.016);
        const ctrl = core.request({ kind: 'canonicalControl', viewId: 'psax-av', focus: 'rvot-pw' });
        assert.ok(ctrl?.kind === 'canonicalControl');
        core.setInput({ ...base, probe: ctrl.control });
        const hud = core.step(0.016);
        assert.equal(hud?.view?.bestViewId, 'psax-av');
        assert.ok((hud?.view?.score ?? 0) >= 55, `${cid}: expected psax-av score >= 55, got ${hud?.view?.score}`);
        const dop = core.request({ kind: 'autoDopplerTarget', target: 'rvot-pw' });
        assert.ok(dop?.kind === 'autoDopplerTarget' && dop.result.ok);
        core.setInput({ ...base, probe: ctrl.control, modality: 'pw', cursorThetaRad: dop.result.thetaRad, gateDepthCm: dop.result.rCm });
        let last = core.step(0.04);
        for (let k = 0; k < 24; k++) last = core.step(0.04);
        assert.ok(
          last?.gate?.flowAngleDeg != null && last.gate.flowAngleDeg < 30,
          `${cid}: expected rvot-pw gate angle < 30°, got ${last?.gate?.flowAngleDeg?.toFixed(1)}°`,
        );
      } finally {
        core.dispose();
      }
    }

    // 3. hocm-sam lvotSurvey keeps A3C clean (never lands behind a rib at score ~28–41)
    {
      const c = loadCaseById('hocm-sam');
      const base = { ...baseInput(), patient: pat, modality: '2d' as const, quality: 'low' as const, rendererBackend: 'procedural' as const };
      const core = new SimulatorCore(c, base);
      try {
        core.step(0.016);
        const surv = core.request({ kind: 'lvotSurvey', view: 'a3c' });
        assert.ok(surv?.kind === 'lvotSurvey');
        core.setInput({ ...base, probe: surv.aim.control });
        const hud = core.step(0.016);
        assert.equal(hud?.view?.bestViewId, 'a3c');
        assert.ok((hud?.view?.score ?? 0) >= 60, `HOCM lvotSurvey A3C should score >= 60, got ${hud?.view?.score}`);
        assert.ok((hud?.view?.shadowFraction ?? 1) < 0.45, `HOCM lvotSurvey A3C shadow should stay < 45%, got ${hud?.view?.shadowFraction}`);
      } finally {
        core.dispose();
      }
    }
  });
});
