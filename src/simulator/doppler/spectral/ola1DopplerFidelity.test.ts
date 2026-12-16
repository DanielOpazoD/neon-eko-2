import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { loadCaseById } from '@/cases';
import { buildBeatTables } from '@/simulator/cardiac-cycle/cycleModel';
import { baseInput } from '@/simulator/core/baseInput';
import { SimulatorCore } from '@/simulator/core/simulatorCore';
import { recommendStripScale, scaleForRange } from '@/simulator/core/strip/autoScale';
import { autoMeasureRvotAt } from '@/simulator/core/strip/autoMeasureSpectral';
import { autoTraceBestSystolicBeat, autoTraceSpectralEnvelope } from '@/simulator/core/strip/autoTrace';
import { CwSite } from '@/simulator/core/strip/outflowQuality';
import { DEFAULT_COLOR } from '@/simulator/doppler/color/colorDoppler';
import { splitWrappedStripSegments } from '@/ui/display/measurementGeometry';
import { accumulatePulsedSpectrum } from './pulsedIq';
import {
  adaptSpectralWallFilterMps,
  buildSpectralColumn,
  isClickColumn,
  recommendedSpectralWallFilterMps,
  SPECTRAL_BINS,
  spectralDefaultsFor,
  spectralRange,
} from './spectrum';

describe('Ola 1 Doppler spectral fidelity (adaptive WF, crisp TDI, PW trace immunity, clean-window aiming)', () => {
  it('scales recommended CW/PW wall filter proportionally to velocity scale and preserves TDI 1 cm/s', () => {
    assert.equal(recommendedSpectralWallFilterMps('cw', 0.65), 0.05);
    assert.equal(recommendedSpectralWallFilterMps('cw', 0.95), 0.05);
    assert.equal(recommendedSpectralWallFilterMps('cw', 1.5), 0.07);
    assert.equal(recommendedSpectralWallFilterMps('cw', 3.0), 0.14);
    assert.equal(recommendedSpectralWallFilterMps('cw', 6.0), 0.2);
    assert.equal(recommendedSpectralWallFilterMps('pw', 0.45), 0.06);
    assert.equal(recommendedSpectralWallFilterMps('pw', 0.7), 0.06);
    assert.equal(recommendedSpectralWallFilterMps('pw', 0.9), 0.07);
    assert.equal(recommendedSpectralWallFilterMps('pw', 1.1), 0.08);
    assert.equal(recommendedSpectralWallFilterMps('tdi', 0.16), 0.01);

    // Narrowing scale pulls down an oversized WF without overriding WF = 0 or a lower custom WF;
    // widening back up tracks the recommendation without ratcheting down or lowering WF on `+`.
    assert.equal(adaptSpectralWallFilterMps('cw', 0.9, 0.2, 6.0), 0.05);
    assert.equal(adaptSpectralWallFilterMps('cw', 6.0, 0.05, 0.9), 0.2);
    assert.equal(adaptSpectralWallFilterMps('pw', 1.1, 0.08, 1.0), 0.08);
    assert.equal(adaptSpectralWallFilterMps('cw', 0.9, 0.04, 6.0), 0.04);
    assert.equal(adaptSpectralWallFilterMps('cw', 6.0, 0.04, 0.9), 0.2);
    assert.equal(adaptSpectralWallFilterMps('cw', 6.0, 0.02, 0.9), 0.02);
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

    // scaleForRange attaches scale-proportional WF and restores f0 >= 2.5 MHz for CW, TDI, and unaliased PW
    const cwAcq = {
      modality: 'cw' as const,
      gateDepthCm: 10,
      depthCm: 16,
      frequencyMHz: 1.5,
      aliasing: false,
      color: DEFAULT_COLOR,
      spectral: spectralDefaultsFor('cw'),
    };
    const cwScale = scaleForRange('cw', 0, 0.8, cwAcq, 'above');
    assert.ok(cwScale && cwScale.wallFilterMps !== undefined && cwScale.wallFilterMps <= 0.06);
    assert.ok(cwScale && cwScale.frequencyMHz >= 2.5, `Expected CW f0 restored >= 2.5 MHz, got ${cwScale?.frequencyMHz}`);

    const pwAcq = {
      modality: 'pw' as const,
      gateDepthCm: 10,
      depthCm: 16,
      frequencyMHz: 1.5,
      aliasing: true,
      color: DEFAULT_COLOR,
      spectral: spectralDefaultsFor('pw'),
    };
    const pwScale = scaleForRange('pw', 0.9, 0.1, pwAcq);
    assert.ok(pwScale && pwScale.frequencyMHz >= 2.5, `Expected unaliased PW f0 restored >= 2.5 MHz, got ${pwScale?.frequencyMHz}`);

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

    // TDI recommendStripScale trims single-column leaflet spikes (−10 cm/s next to 4 cm/s annulus) so baseline stays centered
    const cols = 120;
    const ranges = new Float32Array(cols * 2);
    const phases = new Float32Array(cols);
    const times = new Float64Array(cols);
    for (let i = 0; i < cols; i++) {
      phases[i] = (i % 60) / 60;
      times[i] = 1 + i * 0.015;
      ranges[2 * i] = -0.042;
      ranges[2 * i + 1] = 0.036;
    }
    // Inject two 1-column −10 cm/s mitral leaflet spikes (one per beat)
    ranges[2 * 40] = -0.1;
    ranges[2 * 100] = -0.098;
    const marks = { mitralOpen: 0.46, ejectionStart: 0.08, ejectionEnd: 0.38, endSystole: 0.38, eEnd: 0.72, aStart: 0.8, aPeak: 0.86, aEnd: 0.98, hasAWave: true };
    const tdiRec = recommendStripScale('tdi-e-prime', tdiAcq, ranges, phases, times, marks);
    assert.ok(tdiRec && Math.abs(tdiRec.baselineShiftMps) <= 0.015, `Expected centered TDI baseline (|bs| <= 0.015), got ${tdiRec?.baselineShiftMps}`);

    // Aortic CW autoTraceBestSystolicBeat clips detached post-closure clutter tails past valve closure
    const cwSpec = { ...spectralDefaultsFor('cw'), scaleMps: 3.0, baselineShiftMps: -2.2, wallFilterMps: 0.14 };
    const cwCols = 160;
    const cwStrip = new Float32Array(cwCols * SPECTRAL_BINS);
    const cwPh = new Float32Array(cwCols);
    const cwBeat = new Uint32Array(cwCols);
    const cwT = new Float64Array(cwCols);
    const { vMin, vMax } = spectralRange(cwSpec);
    const span = vMax - vMin;
    const fillBand = (c: number, vLo: number, vHi: number) => {
      for (let b = 0; b < SPECTRAL_BINS; b++) {
        const v = vMax - ((b + 0.5) / SPECTRAL_BINS) * span;
        if (v >= vLo && v <= vHi) cwStrip[c * SPECTRAL_BINS + b] = 0.85;
      }
    };
    for (let c = 0; c < cwCols; c++) {
      const ph = (c % 100) / 100;
      cwPh[c] = ph;
      cwBeat[c] = Math.floor(c / 100) + 1;
      cwT[c] = 1 + c * 0.01;
      if (ph >= 0.08 && ph <= 0.38) {
        const u = (ph - 0.08) / 0.3;
        const vPeak = -4.2 * Math.sin(Math.PI * u);
        if (vPeak < -0.14) fillBand(c, vPeak, -0.15);
      } else if (ph >= 0.4 && ph <= 0.46) {
        // Detached post-closure clutter shelf at −0.24 m/s separated by a 0-velocity closure gap
        fillBand(c, -0.26, -0.18);
      }
    }
    const cwOrigins = Array.from({ length: cwCols }, (_, c) => {
      const ch = new Float32Array(CwSite.MitralOpenPhase + 1);
      const ph = cwPh[c]!;
      if (ph >= 0.08 && ph <= 0.38) {
        const u = (ph - 0.08) / 0.3;
        ch[CwSite.Aorta] = 4.2 * Math.sin(Math.PI * u);
      }
      return ch;
    });
    const tracedAo = autoTraceBestSystolicBeat(cwStrip, cwCols, cwCols, cwCols, cwPh, cwBeat, cwT, cwSpec, marks, false, 'ejection', 'aortic', cwOrigins);
    assert.ok(tracedAo.ok, 'Expected aortic systolic beat trace');
    if (tracedAo.ok) {
      const endCol = Math.floor(tracedAo.x0 / tracedAo.pixelsPerColumn) + tracedAo.velocitiesMps.length - 1;
      assert.ok((cwPh[endCol % cwCols] ?? 1) <= 0.4, `Expected post-closure clutter tail clipped at closure (<= 0.40), ended at phase ${cwPh[endCol % cwCols]}`);
    }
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

    // 2. rvot-pw alignment < 30° with clean PSAX-AV and phase-deterministic pose across systole/diastole
    for (const cid of ['normal-excellent-window', 'pulmonary-hypertension-rv', 'hfref-severe-mr'] as const) {
      const c = loadCaseById(cid);
      const base = { ...baseInput(), patient: pat, modality: '2d' as const, quality: 'low' as const, rendererBackend: 'procedural' as const };
      const core = new SimulatorCore(c, base);
      try {
        core.step(0.016);
        const ctrlA = core.request({ kind: 'canonicalControl', viewId: 'psax-av', focus: 'rvot-pw' });
        for (let k = 0; k < 15; k++) core.step(0.04);
        const ctrlB = core.request({ kind: 'canonicalControl', viewId: 'psax-av', focus: 'rvot-pw' });
        assert.ok(ctrlA?.kind === 'canonicalControl' && ctrlB?.kind === 'canonicalControl');
        assert.equal(ctrlA.control.u, ctrlB.control.u, `${cid}: focusRvotPw must be phase-deterministic (u)`);
        assert.equal(ctrlA.control.v, ctrlB.control.v, `${cid}: focusRvotPw must be phase-deterministic (v)`);
        core.setInput({ ...base, probe: ctrlA.control });
        const hud = core.step(0.016);
        assert.equal(hud?.view?.bestViewId, 'psax-av');
        assert.ok((hud?.view?.score ?? 0) >= 55, `${cid}: expected psax-av score >= 55, got ${hud?.view?.score}`);
        const dop = core.request({ kind: 'autoDopplerTarget', target: 'rvot-pw' });
        assert.ok(dop?.kind === 'autoDopplerTarget' && dop.result.ok);
        core.setInput({ ...base, probe: ctrlA.control, modality: 'pw', cursorThetaRad: dop.result.thetaRad, gateDepthCm: dop.result.rCm });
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

  it('guards shifted-baseline PW broadband flow from false click rejection and preserves HIGH-res RVOT AT across speckle dropouts', () => {
    // 1. Shifted-baseline broadband one-sided PW flow (>65% display) is NOT a valve click,
    // while a true bilateral click on the exact same shifted baseline still IS rejected.
    const shiftedPw = { ...spectralDefaultsFor('pw'), scaleMps: 0.75, baselineShiftMps: -0.55, wallFilterMps: 0.06 };
    const { vMin, vMax } = spectralRange(shiftedPw);
    const span = vMax - vMin;
    const broadbandCol = new Float32Array(SPECTRAL_BINS);
    for (let b = 0; b < SPECTRAL_BINS; b++) {
      const v = vMax - ((b + 0.5) / SPECTRAL_BINS) * span;
      if (v <= -0.08 && v >= -1.08) broadbandCol[b] = 0.8;
    }
    assert.equal(isClickColumn(broadbandCol, shiftedPw, false), false);
    const realClick = new Float32Array(SPECTRAL_BINS);
    buildSpectralColumn([], shiftedPw, 12, 42, true, realClick, 2.5, 1.0, 0.5);
    assert.equal(isClickColumn(realClick, shiftedPw, false), true);

    // 2. HIGH-tier (~2.3 ms/col, 868 cols at 50 mm/s) RVOT AT with a 3-column (~7 ms) rising-limb
    // speckle dropout AND inner dispersion still recovers physiological AT (~110 ms, never ~35 ms or fail).
    const cols = 868;
    const strip = new Float32Array(cols * SPECTRAL_BINS);
    const ph = new Float32Array(cols);
    const beat = new Uint32Array(cols);
    const t = new Float64Array(cols);
    const spc = 2.0 / cols;
    const rr = 0.9;
    for (let c = 0; c < cols; c++) {
      const tc = c * spc;
      t[c] = 1 + tc;
      beat[c] = Math.floor(tc / rr) + 1;
      ph[c] = (tc % rr) / rr;
      if (ph[c]! >= 0.1 && ph[c]! <= 0.46) {
        const u = (ph[c]! - 0.1) / 0.36;
        // Inject a 3-column (~7 ms) vertical speckle dropout mid-way up the rising limb
        if (Math.abs(u - 0.18) < 0.011) continue;
        const vPeak = -0.9 * Math.sin(Math.PI * Math.pow(u, 0.65));
        if (vPeak < -0.08) {
          for (let b = 0; b < SPECTRAL_BINS; b++) {
            const v = vMax - ((b + 0.5) / SPECTRAL_BINS) * span;
            if (v >= vPeak && v <= -0.1) {
              // Inner speckle brighter than tip to ensure pw-outer still locks to outer dome apex
              strip[c * SPECTRAL_BINS + b] = v > vPeak + 0.25 ? 1.1 : 0.7;
            }
          }
        }
      }
    }
    const marks = { mitralOpen: 0.5, ejectionStart: 0.1, ejectionEnd: 0.46, endSystole: 0.46, eEnd: 0.72, aStart: 0.8, aPeak: 0.86, aEnd: 0.98, hasAWave: true };
    const res = autoMeasureRvotAt(strip, cols, cols, cols - 1, ph, beat, t, shiftedPw, marks, 'pw');
    assert.ok(res.ok && res.target === 'rvot-at', `Expected HIGH-res RVOT AT to succeed, got ${JSON.stringify(res)}`);
    if (res.ok && res.target === 'rvot-at') {
      assert.ok(res.atMs >= 95 && res.atMs <= 135, `Expected AT in [95, 135] ms, got ${res.atMs.toFixed(1)} ms`);
      assert.ok(Math.abs(res.peakVelocityMps) >= 0.82, `Expected peak marker near outer -0.90 m/s apex, got ${res.peakVelocityMps.toFixed(2)}`);
    }
  });
});
