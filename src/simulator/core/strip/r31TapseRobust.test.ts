import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { describe, it } from 'node:test';
import { loadCaseById } from '@/cases';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { computeHeartPose } from '@/simulator/anatomy/heartModel';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { baseInput } from '@/simulator/core/baseInput';
import { selectMedianTapseCandidate } from '@/simulator/core/requestRouter';
import { SimulatorCore } from '@/simulator/core/simulatorCore';
import { computeGroundTruth } from '@/simulator/hemodynamics/groundTruth';
import { findDopplerTargetFromPolar } from '@/simulator/measurements/autoDopplerTarget';
import { beamFrameFromPose, poseFromControl } from '@/simulator/probe/pose';
import { ProceduralSliceRenderer } from '@/simulator/renderer/procedural/sliceRenderer';
import { scenePhysicsFor } from '@/simulator/renderer/scenePhysics';
import { allocPolarFrame, DEFAULT_ACQUISITION, polarSpecFor } from '@/simulator/renderer/types';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import { autoMeasureTapse } from './autoMeasureTapse';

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
  beat1: { excursion: number; dropout?: boolean; jumpCm?: number; esAmp?: number },
  beat2: { excursion: number; dropout?: boolean; jumpCm?: number; esAmp?: number },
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

  const fillBeat = (
    c0: number,
    t0: number,
    cfg: { excursion: number; dropout?: boolean; jumpCm?: number; esAmp?: number },
  ) => {
    for (let i = 0; i < beatCols; i++) {
      const c = c0 + i;
      const p = i / beatCols;
      phases[c] = p;
      times[c] = t0 + p;
      const drop = Boolean(cfg.dropout && p >= 0.22 && p <= 0.44);
      const shift = cfg.jumpCm && p >= 0.26 && p <= 0.46 ? cfg.jumpCm : 0;
      const z0 = ridge(p, cfg.excursion) + shift;
      const amp = drop ? 0 : cfg.esAmp !== undefined && p >= 0.25 ? cfg.esAmp : 165;
      for (let s = 0; s < samples; s++) {
        const z = ((s + 0.5) * depth) / samples;
        grey[s * cols + c] = 24 + amp * bump(z, z0 + 0.09, 0.09) + 120 * bump(z, 13.0, 0.1);
      }
    }
  };
  fillBeat(0, 1.0, beat1);
  fillBeat(beatCols, 2.0, beat2);
  return { ridge, grey, samples, cols, depth, ed, phases, times, head: beatCols * 2 + 2 };
}

function measureTapseWhenReady(core: SimulatorCore, dtS = 0.05, maxExtraSteps = 14) {
  let res = core.request({ kind: 'autoMeasureStrip', target: 'tapse' });
  for (
    let extra = 0;
    extra < maxExtraSteps &&
    res?.kind === 'autoMeasureStrip' &&
    !res.result.ok &&
    res.result.reason === 'incomplete-beat';
    extra++
  ) {
    core.step(dtS, false);
    res = core.request({ kind: 'autoMeasureStrip', target: 'tapse' });
  }
  return res;
}

describe('R31.1 · Robust TAPSE targeting & multi-beat trajectory scoring', () => {
  it('keeps both calipers on a dim moving hinge when a brighter echo appears at ES', () => {
    const beat = { excursion: 1.6, esAmp: 24 };
    const { ridge, grey, samples, cols, depth, ed, phases, times, head } = makeTwoBeatStrip(beat, beat);
    const guide = Object.assign((t: number) => ridge(t % 1, beat.excursion), { offsetCm: () => 0.48 });
    for (let i = 0; i < head; i++) {
      if (phases[i]! < 0.38 || phases[i]! > 0.46) continue;
      const reflector = guide(times[i]!) + 0.09 + 0.28;
      for (let j = 0; j < samples; j++) {
        grey[j * cols + i]! += 200 * bump((j + 0.5) * depth / samples, reflector, 0.09);
      }
    }
    const m = autoMeasureTapse(grey, samples, cols, cols, head, depth, ed, phases, times, MARKS, 'm-mode', guide);
    assert.ok(m.ok && m.target === 'tapse');
    assert.ok(Math.abs(m.tapseCm - beat.excursion) < 0.1, String(m.tapseCm));
    assert.ok(m.review?.needsReview);
  });

  it('contains zero groundTruth references and rejects invalid depthCm cleanly', () => {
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

    const s = makeTwoBeatStrip({ excursion: 1.4 }, { excursion: 1.4 });
    for (const badDepth of [0, -16, Number.NaN, Number.POSITIVE_INFINITY]) {
      const r = autoMeasureTapse(
        s.grey,
        s.samples,
        s.cols,
        s.cols,
        s.head,
        badDepth,
        s.ed,
        s.phases,
        s.times,
        MARKS,
        'm-mode',
      );
      assert.equal(r.ok, false, `depthCm=${badDepth} must fail cleanly`);
    }
  });

  it('scores all complete beats, flags >0.15 cm discrepancy or ambiguity deterministically, and avoids false clippedEnd on 3.0 cm post-ES relaxation', () => {
    // 1. Clean older beat beats corrupted newer beat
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
    assert.ok(cleanPick.ok && cleanPick.target === 'tapse');
    assert.equal(cleanPick.beatIndex, 1, 'must select clean beat 1 over corrupted newer beat 2');
    assert.ok(Math.abs(cleanPick.tapseCm - 1.32) < 0.1);

    // 2. Two reliable beats disagreeing by > 0.15 cm -> explicit beat-discrepancy review flag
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
    assert.equal(discRes.review?.needsReview, true);
    assert.equal(discRes.review?.reason, 'beat-discrepancy');
    assert.ok((discRes.review?.beatSpreadCm ?? 0) > 0.15);

    // 3. Two concordant clean beats -> no false review flag
    const concordant = makeTwoBeatStrip({ excursion: 1.3 }, { excursion: 1.34 });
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
    assert.equal(concRes.review, undefined);

    // 4. Deterministic off-axis / ES contrast collapse -> explicit ambiguous-trajectory review flag
    const collapsed = makeTwoBeatStrip({ excursion: 1.6, esAmp: 10 }, { excursion: 1.6, esAmp: 10 });
    const colHinge = (t: number) => {
      const p = ((t % 1) + 1) % 1;
      return (
        collapsed.ed -
        1.6 *
          (p < 0.05
            ? 0
            : p < 0.34
              ? 0.5 - 0.5 * Math.cos((Math.PI * (p - 0.05)) / 0.29)
              : p <= 0.46
                ? 1
                : Math.max(0, 1 - (p - 0.46) / 0.28))
      );
    };
    const colRes = autoMeasureTapse(
      collapsed.grey,
      collapsed.samples,
      collapsed.cols,
      collapsed.cols,
      collapsed.head,
      collapsed.depth,
      collapsed.ed,
      collapsed.phases,
      collapsed.times,
      MARKS,
      'm-mode',
      colHinge,
    );
    assert.ok(colRes.ok && colRes.target === 'tapse');
    assert.equal(colRes.review?.needsReview, true);
    assert.equal(colRes.review?.reason, 'ambiguous-trajectory');

    // 5. BLOCKING #3 regression: noiseless 3.0 cm TAPSE with 0.47 cm post-ES relaxation before esEndPhase
    // must NOT falsely trigger clippedEnd against esSeed at width - 1!
    const cols = 220;
    const samples = 500;
    const depth = 16;
    const ed = 12.4;
    const excursion = 3.0;
    const phases = Float32Array.from({ length: cols }, (_, i) => i / cols);
    const times = Float64Array.from(phases, (p) => 1 + p);
    const curve = (p: number) =>
      p < 0.05
        ? ed
        : p <= 0.42
          ? ed - excursion * (0.5 - 0.5 * Math.cos((Math.PI * (p - 0.05)) / 0.37))
          : p <= 0.475
            ? ed - excursion + 0.47 * ((p - 0.42) / 0.055)
            : Math.min(ed, ed - excursion + 0.47 + 2.53 * ((p - 0.475) / 0.25));
    const grey = new Uint8ClampedArray(samples * cols);
    for (let c = 0; c < cols; c++) {
      const z0 = curve(phases[c]!);
      for (let s = 0; s < samples; s++) {
        const z = ((s + 0.5) * depth) / samples;
        grey[s * cols + c] = 22 + 165 * bump(z, z0 + 0.09, 0.09) + 120 * bump(z, 13.2, 0.1);
      }
    }
    const fastRelax = autoMeasureTapse(
      grey,
      samples,
      cols,
      cols,
      cols,
      depth,
      ed,
      phases,
      times,
      MARKS,
      'm-mode',
      (t) => curve(t - 1),
    );
    assert.ok(fastRelax.ok && fastRelax.target === 'tapse');
    assert.ok(
      Math.abs(fastRelax.tapseCm - excursion) < 0.12,
      `3.0 cm fast-relax TAPSE expected ~3.00 cm, got ${fastRelax.tapseCm.toFixed(2)} cm`,
    );
    assert.equal(
      fastRelax.review,
      undefined,
      `noiseless 3.0 cm TAPSE with 0.47 cm post-ES relaxation must not false-flag review: ${JSON.stringify(fastRelax.review)}`,
    );
  });

  it('protects >=3-frame ED consensus from 1-frame outlier systolic tie-breakers (BLOCKING #2)', () => {
    const d2r = (deg: number) => (deg * Math.PI) / 180;
    const r2d = (rad: number) => (rad * 180) / Math.PI;

    // 4-of-5 ED majority at -18.8° vs 1 outlier at -16.5°, even when systolic angle is -16.6°
    const majority = selectMedianTapseCandidate(
      [
        { thetaRad: d2r(-18.8), rCm: 13.1 },
        { thetaRad: d2r(-18.85), rCm: 13.1 },
        { thetaRad: d2r(-18.75), rCm: 13.1 },
        { thetaRad: d2r(-18.8), rCm: 13.1 },
        { thetaRad: d2r(-16.5), rCm: 13.0 },
      ],
      [d2r(-16.6)],
    );
    assert.ok(
      Math.abs(r2d(majority.thetaRad) - -18.8) < 0.15,
      `4-of-5 ED majority must not be overruled by 1 outlier, got ${r2d(majority.thetaRad).toFixed(2)}°`,
    );

    // True 2-vs-2 split (no >=3 majority) with close systolic alignment (minSysDist <= 3°, aligned >= 2)
    const split = selectMedianTapseCandidate(
      [
        { thetaRad: d2r(-18.8), rCm: 13.1 },
        { thetaRad: d2r(-18.9), rCm: 13.1 },
        { thetaRad: d2r(-17.3), rCm: 13.0 },
        { thetaRad: d2r(-17.4), rCm: 13.0 },
      ],
      [d2r(-19.2)],
    );
    assert.ok(
      Math.abs(r2d(split.thetaRad) - -18.85) < 0.15,
      `2-vs-2 split must resolve to systolic-aligned -18.85°, got ${r2d(split.thetaRad).toFixed(2)}°`,
    );

    // Split with distant systolic angle (minSysDist > 3°) must NOT invoke systolic tie-breaker
    const farSys = selectMedianTapseCandidate(
      [
        { thetaRad: d2r(-18.8), rCm: 13.1 },
        { thetaRad: d2r(-18.9), rCm: 13.1 },
        { thetaRad: d2r(-17.3), rCm: 13.0 },
        { thetaRad: d2r(-17.4), rCm: 13.0 },
      ],
      [d2r(-23.5)],
    );
    assert.ok(
      Math.abs(r2d(farSys.thetaRad) - -18.1) < 0.25,
      `minSysDist > 3° must skip systolic tie-breaker and keep full median, got ${r2d(farSys.thetaRad).toFixed(2)}°`,
    );

    // 3 spread candidates where only 1 aligns with systole (aligned.length < 2) must NOT collapse onto 1 frame
    const singleAligned = selectMedianTapseCandidate(
      [
        { thetaRad: d2r(-19.2), rCm: 13.1 },
        { thetaRad: d2r(-17.6), rCm: 13.1 },
        { thetaRad: d2r(-17.5), rCm: 13.1 },
      ],
      [d2r(-19.3)],
    );
    assert.ok(
      Math.abs(r2d(singleAligned.thetaRad) - -17.6) < 0.25,
      `aligned.length < 2 must not collapse onto 1 frame, got ${r2d(singleAligned.thetaRad).toFixed(2)}°`,
    );
  });

  it('restricts TAPSE cine pooling to an uninterrupted stationary pose run (BLOCKING #1)', () => {
    const c = loadCaseById('pulmonary-hypertension-rv');
    const { heart, thorax } = buildCaseModels(c, REST_PATIENT);
    const ctrl = canonicalControl(getViewTarget('rv-focused')!, heart, thorax);
    const inp = {
      ...baseInput(),
      probe: ctrl,
      modality: '2d' as const,
      quality: 'low' as const,
      rendererBackend: 'procedural' as const,
      display: { width: 320, height: 240 },
    };
    const core = new SimulatorCore(c, inp);
    try {
      // 1. Build 1.5 beats at base pose, then rock probe +1.8° (inside non-stationary ±2°, outside stationary 0.25°)
      for (let i = 0; i < 20; i++) core.step(0.05, false);
      const beforeAim = core.request({ kind: 'autoDopplerTarget', target: 'tapse' });
      assert.ok(beforeAim?.kind === 'autoDopplerTarget' && beforeAim.result.ok);

      const rockedProbe = { ...ctrl, rockDeg: ctrl.rockDeg + 1.8 };
      core.setInput({ ...inp, probe: rockedProbe });
      core.step(0.05, false);
      const newest = (core as unknown as { cine: { newest: { structure: Uint8Array; spec: Parameters<typeof findDopplerTargetFromPolar>[1] } } }).cine.newest;
      const directRocked = findDopplerTargetFromPolar(newest.structure, newest.spec, 'tapse');
      assert.ok(directRocked.ok);
      const afterAim = core.request({ kind: 'autoDopplerTarget', target: 'tapse' });
      assert.ok(afterAim?.kind === 'autoDopplerTarget' && afterAim.result.ok);
      const diffDeg = Math.abs(((afterAim.result.thetaRad - directRocked.thetaRad) * 180) / Math.PI);
      assert.ok(
        diffDeg <= 0.1,
        `after +1.8° rock, TAPSE aim must match the new rocked frame (diff=${diffDeg.toFixed(2)}°), not stale pre-move ED frames`,
      );

      // 2. Non-2D (M-mode) refFrame after a zoom change must not reuse stale pre-zoom frames
      core.setInput({ ...inp, probe: ctrl, modality: 'm-mode', cursorThetaRad: beforeAim.result.thetaRad, gateDepthCm: beforeAim.result.rCm });
      for (let i = 0; i < 16; i++) core.step(0.05, false);
      core.setInput({
        ...inp,
        probe: ctrl,
        modality: 'm-mode',
        cursorThetaRad: beforeAim.result.thetaRad,
        gateDepthCm: beforeAim.result.rCm,
        settings: { ...inp.settings, zoom: 1.5 },
      });
      core.step(0.05, false);
      const mmNewest = (core as unknown as { cine: { newest: { structure: Uint8Array; spec: Parameters<typeof findDopplerTargetFromPolar>[1] } } }).cine.newest;
      const directZoomed = findDopplerTargetFromPolar(mmNewest.structure, mmNewest.spec, 'tapse');
      assert.ok(directZoomed.ok);
      const zoomedAim = core.request({ kind: 'autoDopplerTarget', target: 'tapse' });
      assert.ok(zoomedAim?.kind === 'autoDopplerTarget' && zoomedAim.result.ok);
      const zoomDiffDeg = Math.abs(((zoomedAim.result.thetaRad - directZoomed.thetaRad) * 180) / Math.PI);
      assert.ok(
        zoomDiffDeg <= 0.1,
        `non-2D refFrame after zoom change must not pool pre-zoom frames (diff=${zoomDiffDeg.toFixed(2)}°)`,
      );
    } finally {
      core.dispose();
    }
  });

  it('keeps pulmonary-hypertension-rv TAPSE strictly within [1.14, 1.46 cm] across >=5 starting phases in BOTH low and high quality, with single-frame fallback', () => {
    const c = loadCaseById('pulmonary-hypertension-rv');
    const truth = computeGroundTruth(c).rightHeart.tapseCm;
    assert.equal(truth, 1.3);
    const { heart, thorax } = buildCaseModels(c, REST_PATIENT);
    const ctrl = canonicalControl(getViewTarget('rv-focused')!, heart, thorax);

    // Single-frame cine fallback (< 3 near-ED frames)
    {
      const inp = {
        ...baseInput(),
        probe: ctrl,
        modality: '2d' as const,
        quality: 'low' as const,
        rendererBackend: 'procedural' as const,
        display: { width: 320, height: 240 },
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

    // Multi-phase sweep across BOTH low (5 full M-mode phases) and high (5 aimed phases + full end-to-end high M-mode)
    for (const quality of ['low', 'high'] as const) {
      const inp = {
        ...baseInput(),
        probe: ctrl,
        modality: '2d' as const,
        quality,
        rendererBackend: 'procedural' as const,
        display: { width: 320, height: 240 },
      };
      const core = new SimulatorCore(c, inp);
      const aimed: { deg: number; thetaRad: number; rCm: number }[] = [];
      try {
        for (let i = 0; i < (quality === 'high' ? 14 : 18); i++) core.step(0.05, false);
        for (let p = 0; p < 5; p++) {
          if (p > 0) for (let i = 0; i < (quality === 'high' ? 1 : 2); i++) core.step(0.05, false);
          const dop = core.request({ kind: 'autoDopplerTarget', target: 'tapse' });
          assert.ok(dop?.kind === 'autoDopplerTarget' && dop.result.ok, `PH [${quality}] phase ${p}: aim failed`);
          aimed.push({ deg: (dop.result.thetaRad * 180) / Math.PI, thetaRad: dop.result.thetaRad, rCm: dop.result.rCm });
        }
        const degs = aimed.map((a) => a.deg);
        const spreadDeg = Math.max(...degs) - Math.min(...degs);
        assert.ok(
          spreadDeg <= 0.6,
          `PH [${quality}] cursor spread ${spreadDeg.toFixed(2)}° should stay <= 0.6° (${degs.map((d) => d.toFixed(2)).join(', ')})`,
        );

        const mmIndices = quality === 'low' ? [0, 1, 2, 3, 4] : [0];
        for (const p of mmIndices) {
          const tgt = aimed[p]!;
          core.setInput({ ...inp, modality: 'm-mode', cursorThetaRad: tgt.thetaRad, gateDepthCm: tgt.rCm });
          const nSteps = 22 + p * 2;
          for (let i = 0; i < nSteps; i++) core.step(0.05, false);
          const m = measureTapseWhenReady(core, 0.05);
          assert.ok(
            m?.kind === 'autoMeasureStrip' && m.result.ok && m.result.target === 'tapse',
            `PH [${quality}] phase ${p} (${tgt.deg.toFixed(2)}°): autoMeasure failed: ${JSON.stringify(m)}`,
          );
          const r = m.result;
          assert.ok(r.ed.xPx < r.es.xPx, 'ED vertex must precede ES vertex');
          assert.ok(Math.abs(r.ed.depthCm - r.es.depthCm - r.tapseCm) < 1e-6);
          assert.ok(
            r.tapseCm >= 1.14 && r.tapseCm <= 1.46,
            `PH [${quality}] phase ${p} (${tgt.deg.toFixed(2)}°): TAPSE ${r.tapseCm.toFixed(2)} cm outside [1.14, 1.46 cm]`,
          );
          core.setInput(inp);
          core.step(0.05, false);
        }
      } finally {
        core.dispose();
      }
    }
  });

  it('maintains accurate TAPSE across normal, PH, HFrEF, and tamponade in BOTH low and high quality', () => {
    const renderer = new ProceduralSliceRenderer();
    const cases: {
      caseId: 'normal-excellent-window' | 'hfref-severe-mr' | 'pericardial-effusion-tamponade';
      mmSteps: number;
    }[] = [
      { caseId: 'normal-excellent-window', mmSteps: 28 },
      { caseId: 'hfref-severe-mr', mmSteps: 28 },
      { caseId: 'pericardial-effusion-tamponade', mmSteps: 38 },
    ];

    for (const { caseId, mmSteps } of cases) {
      const c = loadCaseById(caseId);
      const truth = computeGroundTruth(c).rightHeart.tapseCm;
      const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
      const ctrl = canonicalControl(getViewTarget('rv-focused')!, heart, thorax);

      // 1. High-quality multi-frame near-ED polar targeting (5 near-ED + 2 systolic high-res frames)
      const settings = { ...DEFAULT_ACQUISITION, depthCm: 16 };
      const hiSpec = polarSpecFor(settings, 'high');
      const hiFrame = allocPolarFrame(hiSpec);
      const beam = beamFrameFromPose(poseFromControl(thorax, ctrl));
      const physics = scenePhysicsFor(c, settings);
      const renderHighTarget = (ph: number) => {
        renderer.render(
          { heart, thorax, heartPose: computeHeartPose(heart, cycleStateAt(tables, ph)), physics },
          beam,
          hiSpec,
          0,
          hiFrame,
        );
        return findDopplerTargetFromPolar(hiFrame.structure, hiSpec, 'tapse');
      };
      const edCands = [0.0, 0.03, 0.05, 0.07, 0.1]
        .map(renderHighTarget)
        .filter((r): r is Extract<typeof r, { ok: true }> => r.ok);
      assert.ok(edCands.length >= 3, `${caseId} [high]: expected >=3 near-ED targets`);
      const sysThetas = [0.38, 0.45]
        .map(renderHighTarget)
        .filter((r): r is Extract<typeof r, { ok: true }> => r.ok)
        .map((r) => r.thetaRad);
      const highAim = selectMedianTapseCandidate(edCands, sysThetas);

      // 2. End-to-end low-quality acquisition AND verification of the high-aimed cursor on the same M-mode engine
      const base = {
        ...baseInput(),
        probe: ctrl,
        modality: '2d' as const,
        quality: 'low' as const,
        rendererBackend: 'procedural' as const,
        display: { width: 320, height: 240 },
      };
      const core = new SimulatorCore(c, base);
      try {
        for (let i = 0; i < 16; i++) core.step(0.05, false);
        const dopLow = core.request({ kind: 'autoDopplerTarget', target: 'tapse' });
        assert.ok(dopLow?.kind === 'autoDopplerTarget' && dopLow.result.ok, `${caseId} [low]: aim failed`);

        const verifyCursor = (label: string, thetaRad: number, rCm: number, maxErrPct: number) => {
          core.setInput({ ...base, modality: 'm-mode', cursorThetaRad: thetaRad, gateDepthCm: rCm });
          for (let i = 0; i < mmSteps; i++) core.step(0.05, false);
          const m = measureTapseWhenReady(core, 0.05);
          assert.ok(
            m?.kind === 'autoMeasureStrip' && m.result.ok && m.result.target === 'tapse',
            `${caseId} [${label}]: autoMeasure failed: ${JSON.stringify(m)}`,
          );
          const err = (Math.abs(m.result.tapseCm - truth) / truth) * 100;
          assert.ok(
            err <= maxErrPct,
            `${caseId} [${label}]: TAPSE ${m.result.tapseCm.toFixed(2)} cm vs truth ${truth.toFixed(2)} cm (${err.toFixed(1)}%)`,
          );
          assert.equal(
            m.result.tapseCm >= 1.7,
            truth >= 1.7,
            `${caseId} [${label}]: TAPSE ${m.result.tapseCm.toFixed(2)} cm crossed 1.7 cm cutoff (truth ${truth.toFixed(2)})`,
          );
        };

        const maxErr = caseId === 'pericardial-effusion-tamponade' ? 16 : 12.5;
        verifyCursor('low', dopLow.result.thetaRad, dopLow.result.rCm, maxErr);
        if (Math.abs(highAim.thetaRad - dopLow.result.thetaRad) > (0.3 * Math.PI) / 180) {
          verifyCursor('high-aim', highAim.thetaRad, highAim.rCm, Math.max(14.5, maxErr));
        }
      } finally {
        core.dispose();
      }
    }
  });

  it('stays stable across near-annulus cursor nudges (±0.5°, ±1°, ±2°) and surfaces review on clearly off-axis trajectories', () => {
    // 1. PH RV-focused nudge sweep including ±0.5°, -1°, +1.5° medial cliff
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
        display: { width: 320, height: 240 },
      };
      const core = new SimulatorCore(c, inp);
      try {
        for (let i = 0; i < 16; i++) core.step(0.05, false);
        const dop = core.request({ kind: 'autoDopplerTarget', target: 'tapse' });
        assert.ok(dop?.kind === 'autoDopplerTarget' && dop.result.ok);
        const baseTheta = dop.result.thetaRad;
        const baseR = dop.result.rCm;

        const results = new Map<number, { tapseCm: number; needsReview: boolean }>();
        for (const dDeg of [-1, -0.5, 0, 0.5, 1.5]) {
          core.setInput({
            ...inp,
            modality: 'm-mode',
            cursorThetaRad: baseTheta + (dDeg * Math.PI) / 180,
            gateDepthCm: baseR,
          });
          for (let i = 0; i < (dDeg === 1.5 ? 36 : 22); i++) core.step(0.05, false);
          const res = measureTapseWhenReady(core, 0.05);
          assert.ok(
            res?.kind === 'autoMeasureStrip' && res.result.ok && res.result.target === 'tapse',
            `PH nudge ${dDeg}° failed: ${JSON.stringify(res)}`,
          );
          results.set(dDeg, {
            tapseCm: res.result.tapseCm,
            needsReview: Boolean(res.result.review?.needsReview),
          });
        }

        const center = results.get(0)!.tapseCm;
        assert.ok(center >= 1.14 && center <= 1.46, `PH 0° TAPSE ${center.toFixed(2)} cm outside [1.14, 1.46]`);
        for (const dDeg of [-0.5, 0.5]) {
          const val = results.get(dDeg)!.tapseCm;
          assert.ok(val >= 1.06 && val <= 1.46, `PH nudge ${dDeg}° TAPSE ${val.toFixed(2)} cm outside [1.06, 1.46]`);
        }
        assert.equal(
          results.get(1.5)!.needsReview,
          true,
          `PH +1.5° medial off-annulus cliff must flag review: ${JSON.stringify(results.get(1.5))}`,
        );
      } finally {
        core.dispose();
      }
    }

    // 2. Normal RV-focused: 0° & +0.5° stay clean and accurate; lateral -2° off-annulus reliably flags review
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
        display: { width: 320, height: 240 },
      };
      const core = new SimulatorCore(c, inp);
      try {
        for (let i = 0; i < 16; i++) core.step(0.05, false);
        const dop = core.request({ kind: 'autoDopplerTarget', target: 'tapse' });
        assert.ok(dop?.kind === 'autoDopplerTarget' && dop.result.ok);
        const baseTheta = dop.result.thetaRad;
        const baseR = dop.result.rCm;

        const run = (dDeg: number) => {
          core.setInput({
            ...inp,
            modality: 'm-mode',
            cursorThetaRad: baseTheta + (dDeg * Math.PI) / 180,
            gateDepthCm: baseR,
          });
          for (let i = 0; i < 26; i++) core.step(0.05, false);
          const res = measureTapseWhenReady(core, 0.05);
          assert.ok(
            res?.kind === 'autoMeasureStrip' && res.result.ok && res.result.target === 'tapse',
            `normal nudge ${dDeg}° failed: ${JSON.stringify(res)}`,
          );
          return res.result;
        };

        const zero = run(0);
        assert.ok(zero.tapseCm >= 1.94 && zero.tapseCm <= 2.46, `normal 0° TAPSE ${zero.tapseCm}`);
        assert.equal(zero.review, undefined, `normal 0° should not false-flag review`);
        const plusHalf = run(0.5);
        assert.ok(plusHalf.tapseCm >= 1.94 && plusHalf.tapseCm <= 2.48, `normal +0.5° TAPSE ${plusHalf.tapseCm}`);
        const minusTwo = run(-2);
        assert.equal(
          minusTwo.review?.needsReview,
          true,
          `normal -2° lateral off-annulus cursor must surface review flag: ${JSON.stringify(minusTwo)}`,
        );
      } finally {
        core.dispose();
      }
    }
  });
});
