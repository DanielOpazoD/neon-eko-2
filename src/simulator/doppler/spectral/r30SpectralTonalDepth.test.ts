import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { loadCaseById } from '@/cases';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { baseInput } from '@/simulator/core/baseInput';
import type { SimInput } from '@/simulator/core/protocol';
import { SimulatorCore } from '@/simulator/core/simulatorCore';
import { applySpectralRejectCurve } from '@/simulator/core/strip/stripPainter';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import { accumulateContinuousWaveSpectrum } from './pulsedIq';
import {
  isClickColumn,
  SPECTRAL_BINS,
  spectralDefaultsFor,
  spectralDisplayLevel,
  spectralRange,
  type SpectralSettings,
  type VelocitySample,
} from './spectrum';

function renderedGray(stored: number, gainDb = 0, reject = 0): number {
  const level = spectralDisplayLevel(stored, gainDb);
  return applySpectralRejectCurve(level, reject) * 255;
}

interface BandStats {
  vPeakMps: number;
  q1: number;
  q2: number;
  q3: number;
  q4: number;
  rim: number;
  bodyMean: number;
}

function measureStripQuartiles(
  core: SimulatorCore,
  spectral: SpectralSettings,
  sign: 1 | -1,
  phaseWindow: readonly [number, number],
  isCw: boolean,
): BandStats {
  const st = core.spectralStrip;
  assert.ok(st && st.data && st.display, 'expected populated spectral strip');
  const nCols = Math.min(st.cols, st.head);
  const { vMin, vMax } = spectralRange(spectral);
  const span = vMax - vMin;

  let bestVPeak = 0;
  const colPeaks: Array<{ col: number; vExt: number }> = [];
  for (let col = 0; col < nCols; col++) {
    const ph = st.phase[col]!;
    if (ph < phaseWindow[0] || ph > phaseWindow[1]) continue;
    const envCol = st.data.subarray(col * SPECTRAL_BINS, (col + 1) * SPECTRAL_BINS);
    if (isClickColumn(envCol, spectral, isCw)) continue;
    let colMax = 0;
    for (let b = 0; b < SPECTRAL_BINS; b++) colMax = Math.max(colMax, envCol[b]!);
    const thr = Math.max(0.22, (isCw ? 0.32 : 0.58) * colMax);
    let vExt = 0;
    for (let b = 0; b < SPECTRAL_BINS; b++) {
      const v = vMax - ((b + 0.5) / SPECTRAL_BINS) * span;
      if (v * sign <= spectral.wallFilterMps) continue;
      if (envCol[b]! >= thr && Math.abs(v) > vExt) vExt = Math.abs(v);
    }
    if (vExt > bestVPeak) bestVPeak = vExt;
    colPeaks.push({ col, vExt });
  }
  assert.ok(bestVPeak > 0, 'expected non-zero flow velocity in phase window');
  const peakCols = colPeaks.filter((p) => p.vExt >= bestVPeak * 0.88).map((p) => p.col);
  assert.ok(peakCols.length >= 3, `expected >= 3 peak columns, got ${peakCols.length}`);

  const bandGray = (f0: number, f1: number): number => {
    const vLo = Math.max(spectral.wallFilterMps * 1.1, f0 * bestVPeak);
    const vHi = f1 * bestVPeak;
    let sum = 0;
    let cnt = 0;
    for (const col of peakCols) {
      for (let b = 0; b < SPECTRAL_BINS; b++) {
        const vAbs = (vMax - ((b + 0.5) / SPECTRAL_BINS) * span) * sign;
        if (vAbs >= vLo && vAbs <= vHi) {
          sum += renderedGray(st.display![col * SPECTRAL_BINS + b]!);
          cnt++;
        }
      }
    }
    assert.ok(cnt > 0, `no bins in band [${vLo.toFixed(2)}..${vHi.toFixed(2)} m/s]`);
    return sum / cnt;
  };

  const q1 = bandGray(0.15, 0.35);
  const q2 = bandGray(0.35, 0.55);
  const q3 = bandGray(0.55, 0.75);
  const q4 = bandGray(0.75, 0.95);
  const rim = bandGray(0.9, 1.0);
  return { vPeakMps: bestVPeak, q1, q2, q3, q4, rim, bodyMean: (q1 + q2 + q3 + q4) / 4 };
}

describe('R30.1 CW/PW/TDI spectral tonal depth', () => {
  it('produces physically graded beam-weighted entrainment roll-off in CW I/Q synthesis without losing outer vena contracta rim', () => {
    const sCw: SpectralSettings = {
      ...spectralDefaultsFor('cw'),
      scaleMps: 3.0,
      baselineShiftMps: -2.0,
      wallFilterMps: 0.14,
    };
    // Representative severe AS ray: laminar LVOT + post-stenotic turbulent plume + high-velocity vena contracta
    const raySamples: VelocitySample[] = [
      { v: -0.9, weight: 5.0, dispersion: 0.06, vPerp: 0.1, depthCm: 12.4 },
      { v: -1.8, weight: 2.5, dispersion: 0.65, vPerp: 0.3, depthCm: 16.0 },
      { v: -2.6, weight: 4.0, dispersion: 0.7, vPerp: 0.3, depthCm: 15.3 },
      { v: -3.4, weight: 3.0, dispersion: 0.7, vPerp: 0.25, depthCm: 14.8 },
      { v: -4.25, weight: 10.0, dispersion: 0.7, vPerp: 0.2, depthCm: 14.1 },
    ];
    const avg = new Float64Array(SPECTRAL_BINS);
    const col = new Float32Array(SPECTRAL_BINS);
    const nAvg = 16;
    for (let i = 0; i < nAvg; i++) {
      accumulateContinuousWaveSpectrum(raySamples, sCw, 2.5, 606 + i * 13, 0.2 + i * 0.004, col, 13.7);
      for (let b = 0; b < SPECTRAL_BINS; b++) avg[b] = avg[b]! + col[b]! / nAvg;
    }

    const { vMin, vMax } = spectralRange(sCw);
    const span = vMax - vMin;
    const meanBand = (vLo: number, vHi: number): number => {
      let sum = 0;
      let cnt = 0;
      for (let b = 0; b < SPECTRAL_BINS; b++) {
        const vNeg = -(vMax - ((b + 0.5) / SPECTRAL_BINS) * span);
        if (vNeg >= vLo && vNeg <= vHi) {
          sum += avg[b]!;
          cnt++;
        }
      }
      return sum / Math.max(1, cnt);
    };

    const pLow = meanBand(0.65, 1.5);
    const pMid = meanBand(1.5, 2.5);
    const pHigh = meanBand(3.2, 4.0);
    const pRim = meanBand(4.1, 4.4);
    const dbDrop = 10 * Math.log10(pLow / Math.max(1e-12, pHigh));

    assert.ok(
      pLow > pMid && pMid > pHigh,
      `expected monotonic CW spectral power roll-off (low=${pLow.toFixed(4)} > mid=${pMid.toFixed(4)} > high=${pHigh.toFixed(4)})`,
    );
    assert.ok(
      dbDrop >= 5.0,
      `expected >= 5 dB physical power roll-off from low-velocity core to high-velocity shear, got ${dbDrop.toFixed(2)} dB`,
    );
    assert.ok(
      pRim > 0.05 * pLow,
      `outer vena contracta rim must stay clearly resolved above floor (rim=${pRim.toFixed(4)}, low=${pLow.toFixed(4)})`,
    );
  });

  it('gives severe AS CW rich monotonic tonal gradation while keeping outer peak envelope and auto-measurements exact', () => {
    const c = loadCaseById('aortic-stenosis-severe');
    const { heart, thorax } = buildCaseModels(c, REST_PATIENT);
    const base: SimInput = {
      ...baseInput(),
      probe: canonicalControl(getViewTarget('a5c'), heart, thorax),
      modality: '2d',
      quality: 'low',
      rendererBackend: 'procedural',
      display: { width: 480, height: 380 },
    };
    const core = new SimulatorCore(c, base);
    try {
      core.step(0.05);
      const aim = core.request({ kind: 'canonicalControl', viewId: 'a5c', focus: 'av-cw' });
      assert.ok(aim?.kind === 'canonicalControl');
      const aligned = { ...base, probe: aim.control };
      core.setInput(aligned);
      for (let i = 0; i < 20; i++) core.step(0.05, false);
      core.step(0.1);
      const tgt = core.request({ kind: 'autoDopplerTarget', target: 'av-cw' });
      assert.ok(tgt?.kind === 'autoDopplerTarget' && tgt.result.ok);

      const spectral: SpectralSettings = {
        ...spectralDefaultsFor('cw'),
        scaleMps: 3.0,
        baselineShiftMps: -2.0,
        wallFilterMps: 0.14,
      };
      core.setInput({
        ...aligned,
        modality: 'cw',
        cursorThetaRad: tgt.result.thetaRad,
        gateDepthCm: tgt.result.rCm,
        spectral,
      });
      for (let i = 0; i < 48; i++) core.step(0.05, false);

      const onAxis = measureStripQuartiles(core, spectral, -1, [0.14, 0.3], true);
      assert.ok(
        onAxis.q1 > onAxis.q2 && onAxis.q2 > onAxis.q3 && onAxis.q3 > onAxis.q4 && onAxis.q4 > onAxis.rim,
        `expected strictly monotonic AS CW tonal roll-off Q1>Q2>Q3>Q4>Rim, got ` +
          `[${onAxis.q1.toFixed(1)}, ${onAxis.q2.toFixed(1)}, ${onAxis.q3.toFixed(1)}, ${onAxis.q4.toFixed(1)}, rim=${onAxis.rim.toFixed(1)}]`,
      );
      const spread = onAxis.q1 - onAxis.q4;
      assert.ok(
        spread >= 30,
        `expected >= 30 gray-level dynamic spread from dense core (Q1=${onAxis.q1.toFixed(1)}) to high-vel zone (Q4=${onAxis.q4.toFixed(1)}), got ${spread.toFixed(1)}`,
      );
      assert.ok(
        onAxis.rim >= 95 && onAxis.vPeakMps >= 4.2,
        `expected crisp readable outer envelope at >= 4.2 m/s (rim=${onAxis.rim.toFixed(1)}/255, vPeak=${onAxis.vPeakMps.toFixed(2)} m/s)`,
      );

      // Auto-trace measurements stay firmly within clinical severe AS bounds
      const traced = core.request({ kind: 'autoTraceBeat', outflow: 'aortic' });
      assert.ok(traced?.kind === 'autoTraceBeat' && traced.result.ok, JSON.stringify(traced));
      assert.ok(
        traced.result.vmaxMps >= 4.25 && traced.result.vmaxMps <= 4.45,
        `expected AS Vmax in [4.25, 4.45] m/s, got ${traced.result.vmaxMps.toFixed(3)}`,
      );
      assert.ok(
        traced.result.vtiCm >= 88 && traced.result.vtiCm <= 100,
        `expected AS VTI in [88, 100] cm, got ${traced.result.vtiCm.toFixed(2)}`,
      );
      assert.ok(
        traced.result.meanGradientMmHg >= 44 && traced.result.meanGradientMmHg <= 52,
        `expected AS ΔPm in [44, 52] mmHg, got ${traced.result.meanGradientMmHg.toFixed(2)}`,
      );

      // Off-axis CW (+4 deg) underestimates peak velocity and stays dimmer than on-axis severe AS
      core.setInput({
        ...aligned,
        modality: 'cw',
        cursorThetaRad: tgt.result.thetaRad + (4 * Math.PI) / 180,
        gateDepthCm: tgt.result.rCm,
        spectral: spectralDefaultsFor('cw'),
      });
      for (let i = 0; i < 45; i++) core.step(0.05, false);
      const offAxis = measureStripQuartiles(core, spectralDefaultsFor('cw'), -1, [0.14, 0.3], true);
      assert.ok(
        offAxis.vPeakMps < onAxis.vPeakMps - 1.0,
        `expected off-axis (+4°) CW to lose jet peak velocity (${offAxis.vPeakMps.toFixed(2)} vs ${onAxis.vPeakMps.toFixed(2)} m/s)`,
      );
    } finally {
      core.dispose();
    }
  });

  it('keeps physiological trace TR fainter than severe PH TR while preserving crisp PW mitral and TDI septal modal bands', () => {
    const trSpec: SpectralSettings = {
      ...spectralDefaultsFor('cw'),
      scaleMps: 3.0,
      baselineShiftMps: -1.5,
      wallFilterMps: 0.14,
    };
    const runTr = (caseId: string): BandStats => {
      const c = loadCaseById(caseId);
      const { heart, thorax } = buildCaseModels(c, REST_PATIENT);
      const base: SimInput = {
        ...baseInput(),
        probe: canonicalControl(getViewTarget('a4c'), heart, thorax),
        modality: '2d',
        quality: 'low',
        rendererBackend: 'procedural',
        display: { width: 480, height: 380 },
      };
      const core = new SimulatorCore(c, base);
      try {
        core.step(0.05);
        const aim = core.request({ kind: 'trWindow', window: 'apical' });
        assert.ok(aim?.kind === 'trWindow');
        const aligned = { ...base, probe: aim.aim.control };
        core.setInput(aligned);
        for (let i = 0; i < 20; i++) core.step(0.05, false);
        core.step(0.1);
        const tgt = core.request({ kind: 'autoDopplerTarget', target: 'tr-cw' });
        assert.ok(tgt?.kind === 'autoDopplerTarget' && tgt.result.ok);
        core.setInput({
          ...aligned,
          modality: 'cw',
          cursorThetaRad: tgt.result.thetaRad,
          gateDepthCm: tgt.result.rCm,
          spectral: trSpec,
        });
        for (let i = 0; i < 45; i++) core.step(0.05, false);
        return measureStripQuartiles(core, trSpec, -1, [0.12, 0.34], true);
      } finally {
        core.dispose();
      }
    };

    const severeTr = runTr('pulmonary-hypertension-rv');
    const traceTr = runTr('normal-excellent-window');
    assert.ok(
      severeTr.bodyMean > traceTr.bodyMean + 25,
      `severe PH TR (body=${severeTr.bodyMean.toFixed(1)}/255) must stay substantially denser than physiological trace TR (body=${traceTr.bodyMean.toFixed(1)}/255)`,
    );
    assert.ok(
      Math.max(severeTr.q2, severeTr.q3) - severeTr.rim >= 25,
      `severe PH TR must roll off toward its outer envelope (mid=${Math.max(severeTr.q2, severeTr.q3).toFixed(1)}, rim=${severeTr.rim.toFixed(1)})`,
    );

    // Normal PW mitral and TDI septal keep clean dark hollow windows and sharp bright modal ridges
    const norm = loadCaseById('normal-excellent-window');
    const { heart, thorax } = buildCaseModels(norm, REST_PATIENT);
    const a4c: SimInput = {
      ...baseInput(),
      probe: canonicalControl(getViewTarget('a4c'), heart, thorax),
      modality: '2d',
      quality: 'low',
      rendererBackend: 'procedural',
      display: { width: 480, height: 380 },
    };
    const core = new SimulatorCore(norm, a4c);
    try {
      for (let i = 0; i < 20; i++) core.step(0.05, false);
      core.step(0.1);

      const mvTgt = core.request({ kind: 'autoDopplerTarget', target: 'mitral-inflow' });
      assert.ok(mvTgt?.kind === 'autoDopplerTarget' && mvTgt.result.ok);
      const pwSpec = spectralDefaultsFor('pw');
      core.setInput({
        ...a4c,
        modality: 'pw',
        cursorThetaRad: mvTgt.result.thetaRad,
        gateDepthCm: mvTgt.result.rCm,
        spectral: pwSpec,
      });
      for (let i = 0; i < 45; i++) core.step(0.05, false);
      const pwStats = measureStripQuartiles(core, pwSpec, 1, [0.48, 0.62], false);
      assert.ok(
        pwStats.q1 < 15 && pwStats.q2 < 15 && pwStats.q3 < 15 && pwStats.rim > 130,
        `expected hollow PW mitral window (<15) and bright modal band (>130), got Q1..Q3=[${pwStats.q1.toFixed(1)}, ${pwStats.q2.toFixed(1)}, ${pwStats.q3.toFixed(1)}] rim=${pwStats.rim.toFixed(1)}`,
      );

      core.setInput(a4c);
      core.step(0.05);
      const tdiTgt = core.request({ kind: 'autoDopplerTarget', target: 'tdi-septal' });
      assert.ok(tdiTgt?.kind === 'autoDopplerTarget' && tdiTgt.result.ok);
      const tdiSpec = spectralDefaultsFor('tdi');
      core.setInput({
        ...a4c,
        modality: 'tdi',
        cursorThetaRad: tdiTgt.result.thetaRad,
        gateDepthCm: tdiTgt.result.rCm,
        spectral: tdiSpec,
      });
      for (let i = 0; i < 45; i++) core.step(0.05, false);
      const tdiStats = measureStripQuartiles(core, tdiSpec, -1, [0.46, 0.62], false);
      assert.ok(
        tdiStats.q1 < 15 && tdiStats.q2 < 15 && tdiStats.q3 < 15 && tdiStats.rim > 140,
        `expected dark TDI background (<15) and sharp annular modal band (>140), got Q1..Q3=[${tdiStats.q1.toFixed(1)}, ${tdiStats.q2.toFixed(1)}, ${tdiStats.q3.toFixed(1)}] rim=${tdiStats.rim.toFixed(1)}`,
      );
    } finally {
      core.dispose();
    }
  });
});
