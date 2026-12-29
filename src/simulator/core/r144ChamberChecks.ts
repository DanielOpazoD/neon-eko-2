import assert from 'node:assert/strict';
import { test } from 'node:test';
import { evaluateCapture } from '@/app/measurementCapture';
import { loadCaseById } from '@/cases';
import { evaluateTechnique, type MeasurementContext } from '@/education/technique';
import { computeHeartPose } from '@/simulator/anatomy/heartModel';
import { maximalBasalChord } from '@/simulator/anatomy/rvDimensions';
import { Structure } from '@/simulator/anatomy/tissue';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { extractLaContour } from '@/simulator/measurements/autoLaVolume';
import { getMeasurementSpec } from '@/simulator/measurements/protocol';
import { matchesRvLongAxis } from '@/simulator/measurements/rvContour';
import { discProfileFromContour, openAnnularTrace } from '@/simulator/measurements/simpson';
import { beamFrameFromPose, poseFromControl } from '@/simulator/probe/pose';
import { ProceduralSliceRenderer } from '@/simulator/renderer/procedural/sliceRenderer';
import { scenePhysicsFor } from '@/simulator/renderer/scenePhysics';
import { allocPolarFrame, DEFAULT_ACQUISITION } from '@/simulator/renderer/types';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import { baseInput } from './baseInput';
import { SimulatorCore } from './simulatorCore';

test('49 · open narrow LV A2C traces keep every click and the exact second hinge', () => {
  for (const clicks of [9, 15, 20]) {
    const apex = Math.floor(clicks / 2);
    const pts = Array.from({ length: clicks }, (_, i) => {
      const t = (i - apex) / (i < apex ? apex : clicks - 1 - apex);
      return { x: 1.12 * t, y: 7.79 * (1 - t * t) };
    });
    const open = openAnnularTrace(pts);
    assert.equal(open, pts);
    assert.equal(open.length, clicks);
    assert.deepEqual(open.at(-1), { x: 1.12, y: 0 });
    assert.equal(discProfileFromContour(pts, 1)!.longAxisCm, 7.79);
  }
});

test('49 · a narrow closed Simpson trace trims only a straight return to the starting hinge', () => {
  const pts = [{ x: -1.1, y: 0 }, { x: -2, y: 4 }, { x: 0, y: 8 }, { x: 2, y: 4 }, { x: 1.1, y: 0 }];
  const first = pts[0]!;
  for (const closed of [[...pts, first], [...pts, { x: 0, y: 0 }, first]]) {
    const open = openAnnularTrace(closed);
    assert.deepEqual(open, pts);
    assert.equal(open.at(-1), pts.at(-1));
    assert.deepEqual(discProfileFromContour(closed, 1)!.base, { x: 0, y: 0 });
  }
  const curved = [...pts, { x: -0.7, y: 0.7 }, first];
  const backtracking = [...pts, { x: -0.8, y: 0 }, { x: -0.4, y: 0 }, first];
  assert.equal(openAnnularTrace(curved), curved);
  assert.equal(openAnnularTrace(backtracking), backtracking);
});

test('49 · tethered HFrEF LA closes at the fibrous ring and the discs run parallel to it', () => {
  const c = loadCaseById('hfref-severe-mr');
  const core = new SimulatorCore(c, baseInput());
  try {
    const { heart, thorax, tables } = core.models;
    const phase = (tables.timings.mitralOpenS - 0.004) / tables.rrS;
    const spec = { lines: 112, samples: 180, depthCm: 20, sectorRad: 100 * Math.PI / 180, focusCm: 9, elevationSamples: 1 };
    const probe = canonicalControl(getViewTarget('a4c'), heart, thorax);
    const frame = allocPolarFrame(spec);
    const heartPose = computeHeartPose(heart, cycleStateAt(tables, phase));
    new ProceduralSliceRenderer().render(
      { heart, thorax, heartPose, physics: scenePhysicsFor(c, DEFAULT_ACQUISITION) },
      beamFrameFromPose(poseFromControl(thorax, probe)), spec, phase, frame,
    );
    const trace = extractLaContour(frame.structure, spec);
    assert.ok(trace);
    const pts = trace.contourCm;
    const a = pts[0]!, b = pts.at(-1)!;
    for (const p of [a, b]) {
      const line = Math.floor((Math.atan2(p.x, p.y) / spec.sectorRad + 0.5) * spec.lines);
      const sample = Math.floor(Math.hypot(p.x, p.y) / spec.depthCm * spec.samples);
      // The endpoint is the atrial blood cell immediately adjacent to the
      // fibrous insertion, never a point on the apical tenting funnel.
      assert.equal(frame.structure[line * spec.samples + sample], Structure.LaCavity);
      assert.ok(frame.structure.some((s, i) => s === Structure.MitralAnnulus &&
        Math.abs(Math.floor(i / spec.samples) - line) <= 1 &&
        Math.abs(i % spec.samples - sample) <= 2));
    }
    const height = (p: typeof a) =>
      ((b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x)) / Math.hypot(b.x - a.x, b.y - a.y);
    assert.ok(pts.every(p => height(p) >= -1e-8));
    assert.ok(Math.abs(trace.longAxisCm - Math.max(...pts.map(height))) < 1e-8);
    const profile = discProfileFromContour(pts, 1, 20, 'annular-normal')!;
    assert.ok(Math.abs((profile.apex.x - profile.base.x) * (b.x - a.x) +
      (profile.apex.y - profile.base.y) * (b.y - a.y)) < 1e-8);
  } finally { core.dispose(); }
});

test('49 · RVD1 searches the entire basal third, including a wider early shoulder', () => {
  const chord = maximalBasalChord(7.5, t => ({
    level: t, valueCm: t > 2.5 ? 5 : 3 + Math.exp(-((t - 0.8) ** 2) / 0.02),
  }));
  assert.ok(chord && chord.valueCm > 3.95 && Math.abs(chord.level - 0.8) < 0.05);
});

test('49 · RVD1, RVD2 and RVD3 use the focused ED image, with secondary credit on standard A4C', () => {
  const c = loadCaseById('normal-excellent-window');
  const core = new SimulatorCore(c, baseInput());
  try {
    const { heart, thorax } = core.models;
    const probe = canonicalControl(getViewTarget('rv-focused'), heart, thorax);
    const input = baseInput({ probe });
    core.setInput(input);
    core.step(0);
    for (let i = 0; i < 17; i++) core.step(0.032, false);
    const response = core.request({ kind: 'autoChamberVolume', chamber: 'rv' });
    assert.ok(response?.kind === 'autoChamberVolume' && response.result.ok);
    const { ed, rvBasal, rvMid, rvLong } = response.result;
    assert.equal(ed.viewId, 'rv-focused');
    core.setInput({ ...input, frozen: true, cineOffset: ed.offset, needStructure: true });
    const hud = core.step(0)!;
    for (const [id, caliper] of [['rv-basal', rvBasal], ['rv-mid', rvMid], ['rv-long', rvLong]] as const) {
      assert.ok(caliper, id);
      const spec = getMeasurementSpec(id)!;
      const expected = spec.truth(core.truth)!;
      assert.ok(Math.abs(caliper.valueCm / expected - 1) <= spec.tolerancePct / 100,
        `${id} = ${caliper.valueCm} vs ${expected}`);
      const context: MeasurementContext = {
        modality: '2d', viewId: ed.viewId, viewScore: ed.viewScore,
        phase: ed.phase, phaseMarks: ed.acquisition.phaseMarks, gate: null,
        segmentStructures: caliper.segmentStructures, segmentEndsOutside: caliper.segmentEndsOutside,
      };
      if (id === 'rv-long') {
        const matches = (a: typeof caliper.aPx, b: typeof caliper.bPx) =>
          matchesRvLongAxis(ed.contourPx, a, b, ed.sector.pxPerCm);
        context.rvLongEndpoints = matches(caliper.aPx, caliper.bPx);
        assert.ok(context.rvLongEndpoints && matches(caliper.bPx, caliper.aPx));
        const offAxis = matches(caliper.aPx, rvMid!.bPx);
        assert.equal(evaluateTechnique(spec, { ...context, rvLongEndpoints: offAxis }).score, 0.3);
      }
      const grade = evaluateTechnique(spec, context);
      assert.equal(grade.score, 1, JSON.stringify({ id, ...grade }));
      assert.equal(evaluateTechnique(spec, { ...context, viewId: 'a4c' }).score, 0.75);
      const manual = evaluateCapture(spec, hud, '2d', ed.acquisition.phaseMarks, { segment: [caliper.bPx, caliper.aPx] });
      assert.equal(manual?.score, 1, JSON.stringify({ id, ...manual }));
      if (id === 'rv-long') {
        const short = evaluateCapture(spec, hud, '2d', ed.acquisition.phaseMarks, { segment: [caliper.aPx, rvMid!.bPx] });
        assert.equal(short?.score, 0.3);
      }
    }
  } finally { core.dispose(); }
});
