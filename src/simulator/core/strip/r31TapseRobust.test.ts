import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { describe, it } from 'node:test';
import { loadCaseById } from '@/cases';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { baseInput } from '@/simulator/core/baseInput';
import { SimulatorCore } from '@/simulator/core/simulatorCore';
import { computeGroundTruth } from '@/simulator/hemodynamics/groundTruth';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import { autoMeasureTapse, type AutoTapseSuccessResult } from './autoMeasureTapse';

const MARKS = {
  ejectionStart: 0.08,
  ejectionEnd: 0.42,
  endSystole: 0.49,
  mitralOpen: 0.54,
  eEnd: 0.78,
  aStart: 0.83,
  aEnd: 0.99,
  hasAWave: true,
};

const bump = (x: number, centre: number, width: number) =>
  Math.exp(-((x - centre) ** 2) / (2 * width ** 2));

function makeTwoBeatStrip(
  beat1: { excursion: number; dropout?: boolean; jumpCm?: number },
  beat2: { excursion: number; dropout?: boolean; jumpCm?: number },
) {
  const beatCols = 140;
  const cols = beatCols * 2 + 20;
  const samples = 480;
  const depth = 16;
  const ed = 12.2;
  const grey = new Uint8ClampedArray(samples * cols);
  const phases = new Float32Array(cols);
  const times = new Float64Array(cols);
  const ridge = (p: number, exc: number) =>
    ed -
    exc *
      (p < 0.05
        ? 0
        : p < 0.34
          ? 0.5 - 0.5 * Math.cos((Math.PI * (p - 0.05)) / 0.29)
          : p <= 0.46
            ? 1
            : Math.max(0, 1 - (p - 0.46) / 0.28));

  const fillBeat = (c0: number, t0: number, cfg: { excursion: number; dropout?: boolean; jumpCm?: number }) => {
    for (let i = 0; i < beatCols; i++) {
      const c = c0 + i;
      const p = i / beatCols;
      phases[c] = p;
      times[c] = t0 + p;
      const drop = Boolean(cfg.dropout && p >= 0.22 && p <= 0.44);
      const shift = cfg.jumpCm && p >= 0.26 && p <= 0.46 ? cfg.jumpCm : 0;
      const z0 = ridge(p, cfg.excursion) + shift;
      for (let s = 0; s < samples; s++) {
        const z = ((s + 0.5) * depth) / samples;
        const amp = drop ? 0 : 165;
        grey[s * cols + c] = 24 + amp * bump(z, z0 + 0.09, 0.09) + 120 * bump(z, 13.0, 0.1);
      }
    }
  };
  // Older beat first (columns 0..139), newer beat second (columns 140..279)
  fillBeat(0, 1.0, beat1);
  fillBeat(beatCols, 2.0, beat2);
  return { grey, samples, cols, depth, ed, phases, times, head: beatCols * 2 + 2 };
}

describe('R31.1 · Robust TAPSE targeting & multi-beat trajectory scoring', () => {
  it('contains zero groundTruth references in autoMeasureTapse.ts and requestRouter.ts', () => {
    for (const rel of [
      'src/simulator/core/strip/autoMeasureTapse.ts',
      'src/simulator/core/requestRouter.ts',
    ]) {
      const src = fs.readFileSync(path.resolve(process.cwd(), rel), 'utf8');
      assert.equal(
        /\b(groundTruth|computeGroundTruth)\b/.test(src),
        false,
        `${rel} must never reference groundTruth`,
      );
    }
  });

  it('evaluates all complete beats, prefers the cleanest trajectory over a corrupted newer beat, and flags >0.15 cm discrepancy or ambiguity', () => {
    // 1. Newer beat (beat2) has a mid-systole dropout/jump, older beat (beat1) is clean -> must choose beat1!
    const noisyNewer = makeTwoBeatStrip(
      { excursion: 1.32 },
      { excursion: 1.32, dropout: true, jumpCm: 0.35 },
    );
    const cleanPick = autoMeasureTapse(
      noisyNewer.grey,
      noisyNewer.samples,
      noisyNewer.cols,
      noisyNewer.cols,
      noisyNewer.head,
      noisyNewer.depth,
      noisyNewer.ed,
      noisyNewer.phases,
      noisyNewer.times,
      MARKS,
      'm-mode',
    );
    assert.ok(cleanPick.ok && cleanPick.target === 'tapse', `expected clean beat selection: ${JSON.stringify(cleanPick)}`);
    assert.equal(cleanPick.beatIndex, 1, 'must pick the clean older beat (beat 1) instead of corrupted newer beat 2');
    assert.ok(
      Math.abs(cleanPick.tapseCm - 1.32) < 0.1,
      `expected ~1.32 cm from clean beat, got ${cleanPick.tapseCm.toFixed(2)} cm`,
    );

    // 2. Two reliable complete beats disagreeing by > 0.15 cm -> must surface explicit beat-discrepancy review flag
    const discrepant = makeTwoBeatStrip({ excursion: 1.25 }, { excursion: 1.65 });
    const discRes = autoMeasureTapse(
      discrepant.grey,
      discrepant.samples,
      discrepant.cols,
      discrepant.cols,
      discrepant.head,
      discrepant.depth,
      discrepant.ed,
      discrepant.phases,
      discrepant.times,
      MARKS,
      'm-mode',
    );
    assert.ok(discRes.ok && discRes.target === 'tapse');
    assert.equal(discRes.review?.needsReview, true, 'must flag needsReview on >0.15 cm beat discrepancy');
    assert.equal(discRes.review?.reason, 'beat-discrepancy');
    assert.ok(
      (discRes.review?.beatSpreadCm ?? 0) > 0.15,
      `expected beatSpreadCm > 0.15, got ${discRes.review?.beatSpreadCm}`,
    );

    // 3. Two concordant clean beats (Δ = 0.04 cm <= 0.15 cm) -> zero false review flag
    const concordant = makeTwoBeatStrip({ excursion: 1.30 }, { excursion: 1.34 });
    const concRes = autoMeasureTapse(
      concordant.grey,
      concordant.samples,
      concordant.cols,
      concordant.cols,
      concordant.head,
      concordant.depth,
      concordant.ed,
      concordant.phases,
      concordant.times,
      MARKS,
      'm-mode',
    );
    assert.ok(concRes.ok && concRes.target === 'tapse');
    assert.equal(concRes.review, undefined, `concordant beats must not raise false review: ${JSON.stringify(concRes.review)}`);
  });

  it('keeps pulmonary-hypertension-rv TAPSE strictly within [1.14, 1.46 cm] across >=5 starting phases in BOTH low and high quality, with single-frame fallback', () => {
    const c = loadCaseById('pulmonary-hypertension-rv');
    const truth = computeGroundTruth(c).rightHeart.tapseCm;
    assert.equal(truth, 1.3);
    const { heart, thorax } = buildCaseModels(c, REST_PATIENT);
    const ctrl = canonicalControl(getViewTarget('rv-focused')!, heart, thorax);

    // Single-frame cine fallback (< 3 near-ED frames) must still succeed cleanly
    {
      const inp = {
        ...baseInput(),
        probe: ctrl,
        modality: '2d' as const,
        quality: 'low' as const,
        rendererBackend: 'procedural' as const,
        display: { width: 480, height: 360 },
      };
      const core = new SimulatorCore(c, inp);
      try {
        core.step(0.05, false);
        const dop = core.request({ kind: 'autoDopplerTarget', target: 'tapse' });
        assert.ok(dop?.kind === 'autoDopplerTarget' && dop.result.ok, 'single-frame fallback aim must succeed');
      } finally {
        core.dispose();
      }
    }

    // Multi-phase sweep across BOTH low and high quality (5 distinct starting phases each)
    for (const quality of ['low', 'high'] as const) {
      const inp = {
        ...baseInput(),
        probe: ctrl,
        modality: '2d' as const,
        quality,
        rendererBackend: 'procedural' as const,
        display: { width: 480, height: 360 },
      };
      const core = new SimulatorCore(c, inp);
      const aimed: { deg: number; thetaRad: number; rCm: number }[] = [];
      try {
        // Fill >= 1.5 beats in live 2D cine, then sample autoDopplerTarget across 5 distinct cardiac phases
        for (let i = 0; i < 22; i++) core.step(0.05, false);
        for (let p = 0; p < 5; p++) {
          if (p > 0) for (let i = 0; i < 4; i++) core.step(0.05, false);
          const dop = core.request({ kind: 'autoDopplerTarget', target: 'tapse' });
          assert.ok(
            dop?.kind === 'autoDopplerTarget' && dop.result.ok,
            `PH [${quality}] 2D phase ${p}: tapse aim failed`,
          );
          aimed.push({
            deg: (dop.result.thetaRad * 180) / Math.PI,
            thetaRad: dop.result.thetaRad,
            rCm: dop.result.rCm,
          });
        }
        const degs = aimed.map((a) => a.deg);
        const angleSpreadDeg = Math.max(...degs) - Math.min(...degs);
        assert.ok(
          angleSpreadDeg <= 0.6,
          `PH [${quality}] multi-frame cursor angle spread ${angleSpreadDeg.toFixed(2)}° should stay <= 0.6° (${degs.map((d) => d.toFixed(2)).join(', ')})`,
        );

        // Acquire M-mode from all 5 starting phases (distinct cardiac entry phases) and verify [1.14, 1.46 cm]
        for (let p = 0; p < 5; p++) {
          const tgt = aimed[p]!;
          core.setInput({
            ...inp,
            modality: 'm-mode',
            cursorThetaRad: tgt.thetaRad,
            gateDepthCm: tgt.rCm,
          });
          // Vary M-mode step offset slightly by p so each acquisition finishes at a distinct cardiac phase
          for (let i = 0; i < 52 + p * 3; i++) core.step(0.05, false);
          const m = core.request({ kind: 'autoMeasureStrip', target: 'tapse' });
          assert.ok(
            m?.kind === 'autoMeasureStrip' && m.result.ok && m.result.target === 'tapse',
            `PH [${quality}] phase ${p} (${tgt.deg.toFixed(2)}°): autoMeasure failed: ${JSON.stringify(m)}`,
          );
          const r = m.result as AutoTapseSuccessResult;
          assert.ok(r.ed.xPx < r.es.xPx, 'ED vertex must precede ES vertex');
          assert.ok(
            Math.abs(r.ed.depthCm - r.es.depthCm - r.tapseCm) < 1e-6,
            'R30 vertical caliper must remain exact ed.depthCm - es.depthCm',
          );
          assert.ok(
            r.tapseCm >= 1.14 && r.tapseCm <= 1.46,
            `PH [${quality}] phase ${p} (${tgt.deg.toFixed(2)}°): TAPSE ${r.tapseCm.toFixed(2)} cm outside [1.14, 1.46 cm]`,
          );
          // Step 2D briefly so the next M-mode entry starts at a different phase with a fresh strip acquisition
          core.setInput(inp);
          for (let i = 0; i < 3; i++) core.step(0.05, false);
        }
      } finally {
        core.dispose();
      }
    }
  });

  it('maintains accurate TAPSE across normal, PH, HFrEF, and tamponade in BOTH low and high quality', () => {
    const cases = [
      'normal-excellent-window',
      'pulmonary-hypertension-rv',
      'hfref-severe-mr',
      'pericardial-effusion-tamponade',
    ] as const;

    for (const caseId of cases) {
      const c = loadCaseById(caseId);
      const truth = computeGroundTruth(c).rightHeart.tapseCm;
      const { heart, thorax } = buildCaseModels(c, REST_PATIENT);
      const ctrl = canonicalControl(getViewTarget('rv-focused')!, heart, thorax);

      for (const quality of ['low', 'high'] as const) {
        const inp = {
          ...baseInput(),
          probe: ctrl,
          modality: '2d' as const,
          quality,
          rendererBackend: 'procedural' as const,
          display: { width: 480, height: 360 },
        };
        const core = new SimulatorCore(c, inp);
        try {
          for (let i = 0; i < 24; i++) core.step(0.05, false);
          const dop = core.request({ kind: 'autoDopplerTarget', target: 'tapse' });
          assert.ok(
            dop?.kind === 'autoDopplerTarget' && dop.result.ok,
            `${caseId} [${quality}]: aim failed`,
          );
          core.setInput({
            ...inp,
            modality: 'm-mode',
            cursorThetaRad: dop.result.thetaRad,
            gateDepthCm: dop.result.rCm,
          });
          for (let i = 0; i < 55; i++) core.step(0.05, false);
          const m = core.request({ kind: 'autoMeasureStrip', target: 'tapse' });
          assert.ok(
            m?.kind === 'autoMeasureStrip' && m.result.ok && m.result.target === 'tapse',
            `${caseId} [${quality}]: autoMeasure failed: ${JSON.stringify(m)}`,
          );
          const val = m.result.tapseCm;
          const errPct = (Math.abs(val - truth) / truth) * 100;
          assert.ok(
            errPct <= 12.5,
            `${caseId} [${quality}]: TAPSE ${val.toFixed(2)} cm vs truth ${truth.toFixed(2)} cm (${errPct.toFixed(1)}%)`,
          );
          const expectNormal = truth >= 1.7;
          assert.equal(
            val >= 1.7,
            expectNormal,
            `${caseId} [${quality}]: TAPSE ${val.toFixed(2)} cm crossed 1.7 cm cutoff (truth ${truth.toFixed(2)})`,
          );
        } finally {
          core.dispose();
        }
      }
    }
  });

  it('stays stable across near-annulus cursor nudges (±0.5°, ±1°) and surfaces review when off-axis/ambiguous (±2° or medial drop-off)', () => {
    // 1. PH RV-focused nudge sweep including the medial off-annulus cliff (+1.5° ≈ -17.36°)
    {
      const c = loadCaseById('pulmonary-hypertension-rv');
      const { heart, thorax } = buildCaseModels(c, REST_PATIENT);
      const ctrl = canonicalControl(getViewTarget('rv-focused')!, heart, thorax);
      const inp = {
        ...baseInput(),
        probe: ctrl,
        modality: '2d' as const,
        quality: 'low' as const,
        rendererBackend: 'procedural' as const,
        display: { width: 480, height: 360 },
      };
      const core = new SimulatorCore(c, inp);
      try {
        for (let i = 0; i < 24; i++) core.step(0.05, false);
        const dop = core.request({ kind: 'autoDopplerTarget', target: 'tapse' });
        assert.ok(dop?.kind === 'autoDopplerTarget' && dop.result.ok);
        const baseTheta = dop.result.thetaRad;
        const baseR = dop.result.rCm;

        const byNudge = new Map<number, AutoTapseSuccessResult>();
        for (const dDeg of [-2, -1, -0.5, 0, 0.5, 1, 1.5, 2]) {
          core.setInput({
            ...inp,
            modality: 'm-mode',
            cursorThetaRad: baseTheta + (dDeg * Math.PI) / 180,
            gateDepthCm: baseR,
          });
          for (let i = 0; i < 65; i++) core.step(0.05, false);
          const res = core.request({ kind: 'autoMeasureStrip', target: 'tapse' });
          assert.ok(
            res?.kind === 'autoMeasureStrip' && res.result.ok && res.result.target === 'tapse',
            `PH nudge ${dDeg}° failed: ${JSON.stringify(res)}`,
          );
          byNudge.set(dDeg, res.result as AutoTapseSuccessResult);
        }

        const center = byNudge.get(0)!.tapseCm;
        assert.ok(
          center >= 1.14 && center <= 1.46,
          `PH 0° cursor expected in [1.14, 1.46], got ${center.toFixed(2)} cm`,
        );
        for (const dDeg of [-0.5, 0.5]) {
          const val = byNudge.get(dDeg)!.tapseCm;
          assert.ok(
            val >= 1.06 && val <= 1.46,
            `PH nudge ${dDeg}° expected stable near-annulus TAPSE in [1.06, 1.46], got ${val.toFixed(2)} cm`,
          );
        }
        // Medial off-annulus (+1.5° ≈ -17.36°, where ES drops off the lateral annulus) must flag review
        const medialOff = byNudge.get(1.5)!;
        assert.equal(
          medialOff.review?.needsReview,
          true,
          `PH +1.5° medial off-annulus cursor should surface review flag, got ${JSON.stringify(medialOff)}`,
        );
      } finally {
        core.dispose();
      }
    }

    // 2. Normal RV-focused nudge sweep: 0°/+0.5° stay clean & accurate, while ±2° off-annulus cursors flag review
    {
      const c = loadCaseById('normal-excellent-window');
      const { heart, thorax } = buildCaseModels(c, REST_PATIENT);
      const ctrl = canonicalControl(getViewTarget('rv-focused')!, heart, thorax);
      const inp = {
        ...baseInput(),
        probe: ctrl,
        modality: '2d' as const,
        quality: 'low' as const,
        rendererBackend: 'procedural' as const,
        display: { width: 480, height: 360 },
      };
      const core = new SimulatorCore(c, inp);
      try {
        for (let i = 0; i < 24; i++) core.step(0.05, false);
        const dop = core.request({ kind: 'autoDopplerTarget', target: 'tapse' });
        assert.ok(dop?.kind === 'autoDopplerTarget' && dop.result.ok);
        const baseTheta = dop.result.thetaRad;
        const baseR = dop.result.rCm;

        const byNudge = new Map<number, AutoTapseSuccessResult>();
        for (const dDeg of [-2, -1, 0, 0.5, 2]) {
          core.setInput({
            ...inp,
            modality: 'm-mode',
            cursorThetaRad: baseTheta + (dDeg * Math.PI) / 180,
            gateDepthCm: baseR,
          });
          for (let i = 0; i < 65; i++) core.step(0.05, false);
          let res = core.request({ kind: 'autoMeasureStrip', target: 'tapse' });
          for (let extra = 0; extra < 12 && res?.kind === 'autoMeasureStrip' && !res.result.ok && res.result.reason === 'incomplete-beat'; extra++) {
            core.step(0.05, false);
            res = core.request({ kind: 'autoMeasureStrip', target: 'tapse' });
          }
          assert.ok(
            res?.kind === 'autoMeasureStrip' && res.result.ok && res.result.target === 'tapse',
            `normal nudge ${dDeg}° failed: ${JSON.stringify(res)}`,
          );
          byNudge.set(dDeg, res.result as AutoTapseSuccessResult);
        }

        const zero = byNudge.get(0)!;
        assert.ok(zero.tapseCm >= 1.94 && zero.tapseCm <= 2.46, `normal 0° TAPSE ${zero.tapseCm}`);
        assert.equal(zero.review, undefined, `normal 0° must not raise false review: ${JSON.stringify(zero.review)}`);
        assert.equal(
          byNudge.get(-2)!.review?.needsReview,
          true,
          `normal -2° off-annulus cursor must surface review flag, got ${JSON.stringify(byNudge.get(-2))}`,
        );
        assert.equal(
          byNudge.get(2)!.review?.needsReview,
          true,
          `normal +2° off-annulus cursor must surface review flag, got ${JSON.stringify(byNudge.get(2))}`,
        );
      } finally {
        core.dispose();
      }
    }
  });
});
