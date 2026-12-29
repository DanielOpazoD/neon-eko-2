import assert from 'node:assert/strict';
import { test } from 'node:test';
import { loadCaseById } from '@/cases';
import { cross, dot, normalize, v3 } from '@/core/vec3';
import { strainViewLabel } from '@/simulator/ai/aiReportTypes';
import { finalizeBeatStrainFromTrajectories, STRAIN_KNOTS } from '@/simulator/ai/echoStrainFlow';
import { AV_CUSP_AZIMUTH_RAD, anchorsCached } from '@/simulator/anatomy/anchors';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { classifyAorticRoot } from '@/simulator/anatomy/classify/aorticRoot';
import { ctx } from '@/simulator/anatomy/classify/context';
import { computeHeartPose } from '@/simulator/anatomy/heartModel';
import { mitralLeafletPoint, MV_BINS } from '@/simulator/anatomy/mitralValve';
import { makeSample, Structure, Tissue } from '@/simulator/anatomy/tissue';
import { cycleStateAt, sampleTable, valveEventTimes } from '@/simulator/cardiac-cycle/cycleModel';
import { isovolumicMotion } from '@/simulator/cardiac-cycle/materialMotion';
import { TRICUSPID_LAG_S } from '@/simulator/cardiac-cycle/timing';
import { buildAorticNetwork, descendingAortaReversalMps } from '@/simulator/doppler/flow-primitives/aorticNetwork';
import { buildFlowParams, pulmonaryVeinPeaks } from '@/simulator/doppler/flow-primitives/flowField';
import { pulmonaryVeinVelocityMps } from '@/simulator/doppler/flow-primitives/pulmonaryVeinsFlow';
import { depthLimitedPulsedAcquisition } from '@/simulator/doppler/spectral/scatteringModel';
import { contourContrast } from '@/simulator/measurements/contourContrast';
import { getMeasurementSpec } from '@/simulator/measurements/protocol';
import { velocityReadingMps } from '@/simulator/measurements/stripPoint';
import { beamFrameFromPose, poseFromControl } from '@/simulator/probe/pose';
import { GLSL_HEART } from '@/simulator/renderer/gpu/glslHeart';
import { allocPacked, packScene, PARAM_OFFSET } from '@/simulator/renderer/gpu/paramLayout';
import { computeSectorMapping, cwFocusDiamond, polarToPixel } from '@/simulator/renderer/scanConvert';
import { scenePhysicsFor } from '@/simulator/renderer/scenePhysics';
import { DEFAULT_ACQUISITION, polarSpecFor } from '@/simulator/renderer/types';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import { beamMarks } from '@/ui/cutMap';
import { drawBeamForeground } from '@/ui/CutMapView';
import { baseInput } from './baseInput';

const normal = 'normal-excellent-window', mvp = 'mvp-primary-mr', tamp = 'pericardial-effusion-tamponade';
function model(id: string) {
  const c = loadCaseById(id);
  const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
  const at = (time: number) => cycleStateAt(tables, time / tables.rrS);
  const packedAt = (time: number) => {
    const hp = computeHeartPose(heart, at(time));
    const beam = beamFrameFromPose(poseFromControl(thorax, canonicalControl(getViewTarget('plax'), heart, thorax)));
    const packed = allocPacked();
    const physics = scenePhysicsFor(c, DEFAULT_ACQUISITION);
    packScene({ heart, thorax, heartPose: hp, physics }, beam, polarSpecFor(DEFAULT_ACQUISITION, 'low'), packed);
    return { hp, data: packed.data };
  };
  return { c, heart, thorax, tables, tm: tables.timings, at, packedAt };
}

test('51 · RV buckles after pulmonary closure and remains indented with an open MV during rapid filling', () => {
  const { tm, heart, at, packedAt } = model(tamp);
  for (const t of [0.325, 0.340, tm.pulmonaryCloseS]) assert.equal(at(t).rvRelaxationWindow, 0);
  assert.ok(at(tm.pulmonaryCloseS + 0.005).rvRelaxationWindow! > 0);
  assert.equal(at(tm.mitralOpenS).rvRelaxationWindow, 1);
  const { hp, data } = packedAt(tm.mitralOpenS + tm.eAccelS);
  assert.ok(hp.state.mvOpen > 0.8 && hp.state.rvRelaxationWindow! > 0.85);
  assert.equal(hp.rvCollapse, heart.anatomy.pericardium.tamponade * hp.state.rvRelaxationWindow!);
  assert.equal(data[PARAM_OFFSET.RV_COLLAPSE!], Math.fround(hp.rvCollapse));
  assert.equal(at(tm.mitralOpenS + tm.eAccelS + 0.55 * tm.eDecelS + 0.001).rvRelaxationWindow, 0);
});

test('51 · coaptation at 130 ms, isolated late P2 billowing and identical GPU fibre tables', () => {
  const { tm, tables, packedAt } = model(mvp);
  for (const t of [0.07, 0.13, 0.24, 0.32, tm.ejectionEndS]) {
    const { hp, data } = packedAt(t);
    const mv = hp.valves.mitral;
    const point = (leaf: 0 | 1, s: number) => {
      const p: number[] = [];
      mitralLeafletPoint(mv, leaf, 0, s, p);
      return { v: p[0]! * mv.ux + p[1]! * mv.uy, z: p[2]! };
    };
    const a = point(0, 0), b = point(1, 0);
    const height = (leaf: 0 | 1) => Math.max(...Array.from({ length: 40 }, (_, i) => {
      const p = point(leaf, (i + 1) / 40);
      return a.z + (p.v - a.v) * (b.z - a.z) / (b.v - a.v) - p.z;
    }));
    assert.ok(height(0) <= 0, 'AML crosses the annular plane');
    if (t <= 0.13) {
      assert.equal(sampleTable(tables.mrFlowMlps, t / tm.rrS), 0);
      assert.ok(height(1) <= 0);
      const x = point(0, 1), y = point(1, 1);
      assert.ok(Math.hypot(x.v - y.v, x.z - y.z) < 0.01);
    } else {
      assert.ok(sampleTable(tables.mrFlowMlps, t / tm.rrS) > 0 && height(1) > 0.2);
    }
    for (const [offset, leaf] of [[PARAM_OFFSET.MVL_A_TAB!, mv.anterior], [PARAM_OFFSET.MVL_P_TAB!, mv.posterior]] as const) {
      assert.deepEqual(data.slice(offset + 2 * MV_BINS, offset + 3 * MV_BINS), Float32Array.from(leaf.tent));
    }
  }
});

test('51 · both AV closures end filling and start ipsilateral pressure-driven regurgitation and IVCT', () => {
  for (const [id, rv] of [['hfref-severe-mr', false], ['pulmonary-hypertension-rv', true]] as const) {
    const { tm, tables, at } = model(id);
    const events = valveEventTimes(tables);
    assert.ok(tm.aStartS - tm.pOnsetS >= 0.060 - 1e-9 && tm.aStartS - tm.pOnsetS <= 0.065);
    assert.equal(tm.aEndS, tm.rrS + tm.mvcS);
    assert.ok(tm.mvcS >= 0.025 && tm.mvcS <= 0.030);
    assert.equal(tm.tvcS, tm.mvcS + TRICUSPID_LAG_S);
    const t = rv ? tm.tvcS : tm.mvcS;
    assert.equal((rv ? events.tricuspid : events.mitral)[1], t);
    const key = rv ? 'tvOpen' : 'mvOpen';
    assert.ok(at(0)[key] > 0 && at(t - 0.003)[key] > 0);
    assert.equal(at(t)[key], 0);
    assert.equal(isovolumicMotion(t, tm, 10, rv).rate, 0);
    assert.ok(isovolumicMotion(t + 0.005, tm, 10, rv).rate > 0);
    const velocity = rv ? tables.trVelocityMps : tables.mrVelocityMps;
    const first = (velocity.findIndex(x => x > 0) + 0.5) * tm.rrS / tables.n;
    assert.ok(first >= t && first - t <= tm.rrS / tables.n, `${id} onset ${first}`);
  }
});

test('51 · Ar crosses QRS continuously, grows with filling load and reversed S follows the MR pulse', () => {
  const { c, heart, tables, thorax, tm } = model(mvp);
  const p = buildFlowParams(c, heart, tables, thorax);
  const velocity = (phase: number) => pulmonaryVeinVelocityMps(p, tables, phase);
  assert.ok(velocity(0) < -0.05 && Math.abs(velocity(0.999) - velocity(0.001)) < 0.015);
  for (let i = 0; i < tables.n; i++) {
    const phase = (i + 0.5) / tables.n;
    if (phase * tm.rrS < tm.ejectionStartS || phase * tm.rrS > tm.ejectionEndS) continue;
    assert.equal(velocity(phase) < 0, tables.mrFlowMlps[i]! > 0);
  }
  assert.ok(velocity(0.35) < -0.2);
  assert.equal(velocityReadingMps('pv-s', velocity(0.35)), velocity(0.35));
  const low = pulmonaryVeinPeaks(loadCaseById(normal));
  const high = pulmonaryVeinPeaks(loadCaseById('hfpef-concentric-lvh'));
  assert.ok(high.arMps > low.arMps && high.arMinusAS > 0.03 && high.arMinusAS > low.arMinusAS);
});

test('51 · descending Ao reversal exceeds 20 cm/s into end diastole across the QRS', () => {
  const { heart, thorax, tables, tm } = model('aortic-regurgitation-severe');
  for (const phase of [0.65, 0.75, 0.9, 0.999, 0, tm.mvcS / tm.rrS]) {
    const hp = computeHeartPose(heart, cycleStateAt(tables, phase));
    const edv = descendingAortaReversalMps(buildAorticNetwork(heart, thorax, tables, hp, phase));
    assert.ok(edv > 0.2, `phase ${phase}: ${edv} m/s`);
  }
  assert.deepEqual(getMeasurementSpec('ao-desc-edv')?.modalities, ['pw']);
  assert.equal(getMeasurementSpec('ao-desc-edv')?.phase, 'ed');
});

test('51 · mid-wall GLS and all segments use AVC, excluding a later −22% dip', () => {
  const phases = [0.047, 0.24, 0.44, 0.53, 0.9];
  const knots = [1, 0.92, 0.85, 0.78, 1].map(s =>
    Array.from({ length: STRAIN_KNOTS }, (_, k) => ({ x: 10 + 2 * k * s, y: 30 })));
  const beat = finalizeBeatStrainFromTrajectories(knots, phases, 'a4c', false, 1, 0.44);
  assert.ok(beat);
  assert.equal(beat.phases[0], phases[0]);
  assert.equal(beat.ejectionEnd, 0.44);
  assert.equal(beat.peakFrameIdx, 2);
  assert.ok(Math.abs(beat.glsCurvePct[3]! + 22) < 1e-8);
  assert.ok([beat.glsPct, ...beat.segmentPeakPct].every(x => Math.abs(x + 15) < 1e-8));
  assert.equal(beat.layer, 'mid-miocárdico');
  assert.deepEqual([1, 2, 3].map(strainViewLabel), ['1 vista', '2 vistas', 'GLS triplanar']);
  assert.equal(finalizeBeatStrainFromTrajectories(knots, phases, 'a4c', false, 1, 0.40), null);
});

test('51 · fixed aortic azimuth and the fibrous shelf share CPU and shader labels', () => {
  assert.equal(AV_CUSP_AZIMUTH_RAD, 0.45);
  for (const id of [normal, 'aortic-stenosis-severe', tamp]) {
    const { heart, packedAt } = model(id);
    const { hp, data } = packedAt(0.2);
    const A = anchorsCached(heart);
    const u = normalize(cross(v3(0, 1, 0), A.avAxis)), v = cross(A.avAxis, u);
    const angle = Math.atan2(dot(A.avE1, v), dot(A.avE1, u));
    assert.ok(Math.abs(angle - AV_CUSP_AZIMUTH_RAD) < 1e-12);
    assert.equal(data[PARAM_OFFSET.AV_E1X!], Math.fround(A.avE1.x));
    const mv = hp.valves.mitral, out = makeSample();
    const shelf = { ...ctx, m: heart, hp, A, out, x: mv.cx, y: mv.cy, z: hp.zAnn,
      zHinge: hp.zAnn, rootT: -99, inAnnularRegion: true };
    assert.ok(classifyAorticRoot(shelf));
    assert.equal(out.tissue, Tissue.Fibrous);
    assert.equal(out.structure, Structure.AortomitralCurtain);
  }
  assert.match(GLSL_HEART, /setSample\(s, T_FIBROUS, -dShelf,[^;]+S_AM_CURTAIN\)/);
});

test('51 · CutMap draws the actual CW focus and only the ambiguous PW gates', () => {
  const m = computeSectorMapping(polarSpecFor(DEFAULT_ACQUISITION, 'low'), 340, 260, true);
  const acq = baseInput({ modality: 'cw', cursorThetaRad: 0.12, gateDepthCm: 11 });
  const cw = beamMarks(m, acq);
  assert.deepEqual(cw.focus, cwFocusDiamond(m, 11, 0.12));
  assert.equal(cw.gate.length, 0);
  const pw = baseInput({ ...acq, modality: 'pw' });
  pw.spectral = { ...pw.spectral, gateLengthCm: 0.4, scaleMps: 2.4, hprf: true };
  const { ghostDepthsCm } = depthLimitedPulsedAcquisition(11, 0.4, pw.settings.frequencyMHz, 2.4, undefined, true);
  assert.ok(ghostDepthsCm.length > 0);
  const ghosts = beamMarks(m, pw);
  assert.equal(ghosts.ghostGates?.length, 2 * ghostDepthsCm.length);
  ghosts.ghostGates!.forEach((bar, i) => {
    const p = polarToPixel(m, ghostDepthsCm[i >> 1]! + (i % 2 ? 0.2 : -0.2), 0.12);
    assert.ok(Math.hypot((bar.x0 + bar.x1) / 2 - p.x, (bar.y0 + bar.y1) / 2 - p.y) < 1e-8);
  });
  const ops: string[] = [];
  const canvas = new Proxy({}, { get: (_, key) => (...args: unknown[]) => ops.push(String(key) + args.join(',')) });
  drawBeamForeground(canvas as CanvasRenderingContext2D, cw);
  assert.ok(ops.includes('closePath'));
  drawBeamForeground(canvas as CanvasRenderingContext2D, ghosts);
  assert.ok(ops.includes('setLineDash2,2'));
  pw.spectral.hprf = false;
  assert.equal(beamMarks(m, pw).ghostGates, undefined);
});

test('51 · a sustained grayscale dropout warns in either winding without changing the contour', () => {
  const spec = { ...polarSpecFor(DEFAULT_ACQUISITION, 'high'), lines: 240, samples: 400 };
  const display = new Uint8ClampedArray(spec.lines * spec.samples);
  const wall = [{ x: -2, y: 11 }, { x: -2, y: 6 }, { x: 2, y: 6 }, { x: 2, y: 11 }];
  for (let i = 0; i < display.length; i++) {
    const r = (i % spec.samples + 0.5) * spec.depthCm / spec.samples;
    const a = ((Math.floor(i / spec.samples) + 0.5) / spec.lines - 0.5) * spec.sectorRad;
    display[i] = Math.abs(r * Math.sin(a)) > 2 || r * Math.cos(a) < 6 ? 100 : 15;
  }
  const frame = { spec, display };
  assert.equal(contourContrast(frame, wall)?.qualityHint, null);
  const copy = structuredClone(wall);
  display.fill(12);
  const measured = contourContrast(frame, wall)!;
  assert.ok(measured.lowContrastCm > 13.9 && measured.qualityHint?.includes('contraste'));
  assert.deepEqual(measured, contourContrast(frame, [...wall].reverse()));
  assert.deepEqual(wall, copy);
});
