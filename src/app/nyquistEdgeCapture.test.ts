import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { loadCaseById } from '@/cases';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { baseInput } from '@/simulator/core/baseInput';
import type { SimInput, SimOutput, StripInfo } from '@/simulator/core/protocol';
import { SimulatorCore } from '@/simulator/core/simulatorCore';
import { effectiveSpectralSettings } from '@/simulator/core/strip/stripCalibration';
import { envelopeThreshold, isClickColumn, SPECTRAL_BINS, spectralDefaultsFor } from '@/simulator/doppler/spectral/spectrum';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import { atNyquistEdge, evaluateCapture, regradeNyquistEdge, specFor } from './measurementCapture';

const pwStrip = (over: Partial<StripInfo> = {}) =>
  ({ kind: 'spectral', aliasing: true, x: 0, y: 100, width: 480, height: 200, topValue: 1.25, bottomValue: -0.75, ...over }) as StripInfo;
const yAt = (s: StripInfo, v: number) => s.y + ((s.topValue - v) / (s.topValue - s.bottomValue)) * s.height;
const aliasingFinding = (hud: SimOutput, specId: string, modality: string, pts: { x: number; y: number }[]) =>
  evaluateCapture(specFor(specId), hud, modality, null, { stripPoints: pts })!.findings.find((f) => f.code === 'aliasing');

describe('manual PW/TDI peak at the Nyquist edge', () => {
  it('flags a point at either scale edge of a pulsed strip, not inside it, near zero, or on CW', () => {
    const s = pwStrip();
    assert.equal(atNyquistEdge(s, [{ x: 0, y: s.y }]), true);
    assert.equal(atNyquistEdge(s, [{ x: 0, y: yAt(s, 1.24) }]), true);
    assert.equal(atNyquistEdge(s, [{ x: 0, y: yAt(s, -0.745) }]), true);
    // 2 of 256 bins: a peak 1 % under the edge (HFrEF E 0.95 on a 0.97 scale) is not flagged
    assert.equal(atNyquistEdge(s, [{ x: 0, y: yAt(s, 1.23) }]), false);
    assert.equal(atNyquistEdge(s, [{ x: 0, y: yAt(s, 1.18) }, { x: 0, y: yAt(s, 0.4) }]), false);
    assert.equal(atNyquistEdge(pwStrip({ aliasing: false }), [{ x: 0, y: s.y }]), false);
    // the baseline moved to the edge: the start of a trace there is not a wrapped peak
    const edgeBase = pwStrip({ topValue: 2, bottomValue: 0 });
    assert.equal(atNyquistEdge(edgeBase, [{ x: 0, y: edgeBase.y + edgeBase.height }]), false);
  });

  it('adds one warn line naming aliasing and its remedies to PW/TDI velocity and VTI specs only', () => {
    const strip = pwStrip();
    const hud = { phase: 0.65, strip, gate: null, view: { bestViewId: 'a4c', score: 85 } } as unknown as SimOutput;
    const top = [{ x: 0, y: strip.y + 1 }];
    const pw = aliasingFinding(hud, 'mitral-e', 'pw', top);
    assert.equal(pw?.level, 'warn');
    assert.match(pw?.message ?? '', /Nyquist \(aliasing\).*escala.*línea de base.*usa CW/);
    // PW-only sites: CW there records another flow (the aortic jet at the LVOT), so it is not offered
    const lvot = aliasingFinding(hud, 'lvot-vti', 'pw', top);
    assert.equal(lvot?.level, 'warn');
    assert.match(lvot?.message ?? '', /muestra antes de la aceleración/);
    assert.doesNotMatch(lvot?.message ?? '', /CW/);
    assert.doesNotMatch(aliasingFinding(hud, 'lvot-peak-velocity', 'pw', top)?.message ?? '', /CW/);
    assert.doesNotMatch(aliasingFinding(hud, 'mitral-a', 'pw', top)?.message ?? 'x', /CW/);
    assert.equal(aliasingFinding(hud, 'mitral-e', 'pw', [{ x: 0, y: yAt(strip, 0.8) }]), undefined);
    assert.equal(aliasingFinding(hud, 'mitral-e', 'cw', top), undefined);
    assert.equal(aliasingFinding(hud, 'mitral-dt', 'pw', top), undefined);
    const tdi = aliasingFinding(hud, 'e-prime-septal', 'tdi', top);
    assert.equal(tdi?.level, 'warn');
    assert.doesNotMatch(tdi?.message ?? '', /CW/);
  });

  it('re-judges only the edge finding when a point is dragged, on and off the edge', () => {
    const strip = pwStrip();
    const hud = { phase: 0.65, strip, gate: null, view: { bestViewId: 'a4c', score: 85 } } as unknown as SimOutput;
    const spec = specFor('mitral-e');
    const onEdge = evaluateCapture(spec, hud, 'pw', null, { stripPoints: [{ x: 0, y: strip.y }] })!;
    const offEdge = evaluateCapture(spec, hud, 'pw', null, { stripPoints: [{ x: 0, y: yAt(strip, 0.8) }] })!;
    const down = regradeNyquistEdge(onEdge, spec, hud, 'pw', [{ x: 0, y: yAt(strip, 0.8) }])!;
    assert.deepEqual(down.findings, offEdge.findings);
    assert.ok(Math.abs(down.score - offEdge.score) < 1e-12);
    const up = regradeNyquistEdge(offEdge, spec, hud, 'pw', [{ x: 0, y: strip.y }])!;
    assert.equal(up.findings.filter((f) => f.code === 'aliasing').length, 1);
    assert.ok(Math.abs(up.score - onEdge.score) < 1e-12);
    assert.equal(regradeNyquistEdge(offEdge, spec, hud, 'pw', [{ x: 0, y: yAt(strip, 0.7) }]), offEdge);
  });

  // the point a learner clicks as the peak: the outermost envelope bin of the strip (click columns aside)
  function peakClick(caseId: string, view: string, target: 'mitral-inflow' | 'lvot', spectral: { scaleMps: number; baselineShiftMps: number }, sign: 1 | -1, dGateCm = 0) {
    const c = loadCaseById(caseId);
    const { heart, thorax } = buildCaseModels(c, REST_PATIENT);
    const base: SimInput = {
      ...baseInput(),
      probe: canonicalControl(getViewTarget(view), heart, thorax),
      modality: '2d',
      quality: 'high',
      rendererBackend: 'procedural',
      display: { width: 480, height: 380 },
    };
    const core = new SimulatorCore(c, base);
    try {
      for (let i = 0; i < 18; i++) core.step(0.05);
      const res = core.request({ kind: 'autoDopplerTarget', target });
      assert.ok(res?.kind === 'autoDopplerTarget' && res.result.ok, `${caseId} ${target} gate`);
      const sp = { ...spectralDefaultsFor('pw'), ...spectral };
      const inp: SimInput = { ...base, modality: 'pw', spectral: sp, cursorThetaRad: res.result.thetaRad, gateDepthCm: res.result.rCm + dGateCm };
      core.setInput(inp);
      let out: SimOutput | null = null;
      for (let i = 0; i < 60; i++) out = core.step(0.05) ?? out;
      const st = core.spectralStrip!;
      const eff = effectiveSpectralSettings({ modality: 'pw', spectral: sp, color: inp.color, depthCm: inp.settings.depthCm,
        gateDepthCm: inp.gateDepthCm, frequencyMHz: inp.settings.frequencyMHz, aliasing: true } as Parameters<typeof effectiveSpectralSettings>[0]);
      let bin = sign > 0 ? SPECTRAL_BINS : -1;
      for (let col = 0; col < Math.min(st.cols, st.head); col++) {
        const s = st.data!.subarray(col * SPECTRAL_BINS, (col + 1) * SPECTRAL_BINS);
        if (isClickColumn(s, eff, false)) continue;
        let mx = 0;
        for (let b = 0; b < SPECTRAL_BINS; b++) mx = Math.max(mx, s[b]!);
        if (!(mx > 0)) continue;
        const thr = Math.max(envelopeThreshold(mx, eff), 0.28 * mx);
        for (let b = 0; b < SPECTRAL_BINS; b++) if (s[b]! > thr) bin = sign > 0 ? Math.min(bin, b) : Math.max(bin, b);
      }
      const hud = out!;
      return { hud, pt: { x: hud.strip.x + 10, y: hud.strip.y + ((bin + 0.5) / SPECTRAL_BINS) * hud.strip.height } };
    } finally {
      core.dispose();
    }
  }

  it('warns on the aliased MS mitral E and the AS gate moved toward the valve, not on a normal mitral E', () => {
    const ms = peakClick('mitral-stenosis-severe', 'a4c', 'mitral-inflow', { scaleMps: 1.0, baselineShiftMps: 0.25 }, 1);
    assert.equal(aliasingFinding(ms.hud, 'mitral-e', 'pw', [ms.pt])?.level, 'warn', 'MS mitral E 2.0 m/s on a 1.25 m/s scale');
    const as = peakClick('aortic-stenosis-severe', 'a5c', 'lvot', { scaleMps: 1.0, baselineShiftMps: -0.25 }, -1, 1.0);
    assert.equal(aliasingFinding(as.hud, 'lvot-peak-velocity', 'pw', [as.pt])?.level, 'warn', 'AS gate 1 cm toward the valve');
    const normal = peakClick('normal-excellent', 'a4c', 'mitral-inflow', { scaleMps: 1.0, baselineShiftMps: 0.25 }, 1);
    assert.equal(aliasingFinding(normal.hud, 'mitral-e', 'pw', [normal.pt]), undefined, 'normal mitral E 0.8 m/s');
  });
});
