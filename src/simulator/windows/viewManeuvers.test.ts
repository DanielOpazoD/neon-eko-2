import assert from 'node:assert/strict';
import test from 'node:test';
import { CASE_INPUTS, loadCaseById } from '@/cases';
import { dot, length, sub, v3 } from '@/core/vec3';
import { qRotate } from '@/core/quat';
import { baseInput } from '@/simulator/core/baseInput';
import { SimulatorCore } from '@/simulator/core/simulatorCore';
import { aha17FromCode, lv16FromCode } from '@/simulator/anatomy/lvSegments';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { ribIndexAt } from '@/simulator/anatomy/thoraxModel';
import { beamFrameFromPose, nudgedControl, poseFromControl, steerSectorInPlane } from '@/simulator/probe/pose';
import { shortestArcDeg } from '@/simulator/probe/interpolate';
import { canonicalControl, getViewTarget } from './viewTargets';

test('all ten hearts reach the three canonical sections using a single angular degree of freedom', () => {
  for (const c of CASE_INPUTS) {
    const { heart, thorax } = buildCaseModels(loadCaseById(c.id), REST_PATIENT);
    const preset = (id: string) => canonicalControl(getViewTarget(id), heart, thorax);
    for (const [from, to] of [['a4c', 'a5c'], ['a4c', 'a2c'], ['plax', 'psax-pm']] as const) {
      let start = preset(from);
      const goal = preset(to);
      if (to === 'psax-pm') {
        // the papillary ring turns from the PLAX in its own space: where the long axis climbs one space to keep a dilated
        // root in the sector (aortic regurgitation), the short axis stays in the space below
        const below = nudgedControl(goal, 0, -90);
        const climbed = Math.floor(ribIndexAt(thorax, below.u, below.v)) - Math.floor(ribIndexAt(thorax, start.u, start.v));
        assert.equal(climbed, c.id === 'aortic-regurgitation-severe' ? 1 : 0, c.id);
        if (climbed) start = below;
      }
      const tilt = goal.tiltDeg - start.tiltDeg, turn = shortestArcDeg(start.rotationDeg, goal.rotationDeg);
      if (to === 'a5c') {
        assert.ok(tilt > 0 && tilt < 20, c.id);
        assert.equal(turn, 0);
      } else {
        assert.equal(tilt, 0);
        if (to === 'a2c') assert.ok(turn <= -55 && turn >= -65, c.id);
        else assert.equal(turn, 90);
      }
      const reached = nudgedControl(start, tilt, turn);
      assert.deepEqual(reached, goal, c.id + ' ' + to);
      const a = beamFrameFromPose(poseFromControl(thorax, start));
      const b = beamFrameFromPose(poseFromControl(thorax, goal));
      assert.deepEqual(a.origin, b.origin);
      if (to === 'psax-pm') {
        const shaft = (control: typeof start) => qRotate(poseFromControl(thorax, control).shaftOrientation, v3(0, 0, 1));
        assert.ok(length(sub(shaft(start), shaft(goal))) < 1e-10);
        assert.ok(length(sub(shaft(goal), b.forward)) < 1e-10, 'papillary ring is centred on the shaft');
        assert.ok(Math.abs(dot(a.normal, b.normal)) < 1e-10);
      } else {
        const invariant = tilt ? 'lateral' : 'forward';
        assert.ok(length(sub(a[invariant], b[invariant])) < 1e-10);
      }
    }
  }
});

test('the panoramic four-chamber fan leaves the shaft and subsequent apical cuts in place', () => {
  const steeringDeg = -6;
  for (const { id } of CASE_INPUTS) {
    const { heart, thorax } = buildCaseModels(loadCaseById(id), REST_PATIENT);
    const original = canonicalControl(getViewTarget('a4c'), heart, thorax);
    const overview = steerSectorInPlane(original, steeringDeg);
    for (const [tilt, turn] of [[0, 0], [4, 0], [-4, 0], [8, 0], [0, -60]]) {
      const poses = [original, overview].map(p => poseFromControl(thorax, nudgedControl(p, tilt!, turn!)));
      const [a, b] = poses.map(p => beamFrameFromPose(p));
      assert.deepEqual(a!.origin, b!.origin);
      assert.ok(length(sub(a!.normal, b!.normal)) < 1e-10, id);
      const shafts = poses.map(p => qRotate(p.shaftOrientation, v3(0, 0, 1)));
      assert.ok(length(sub(shafts[0]!, shafts[1]!)) < 1e-10, id);
      if (!tilt && !turn) assert.ok(Math.abs(dot(a!.forward, b!.forward) - Math.cos(steeringDeg * Math.PI / 180)) < 1e-10);
    }
  }
});

test('the papillary cut crosses exactly the six mid walls throughout a beat in every case', () => {
  for (const { id } of CASE_INPUTS) {
    const c = loadCaseById(id);
    const input = baseInput({ needSegments: true, needStructure: true });
    const core = new SimulatorCore(c, input);
    try {
      const { heart, thorax } = core.models;
      const probe = canonicalControl(getViewTarget('psax-pm'), heart, thorax);
      core.setInput({ ...input, probe });
      const dt = 60 / c.rhythm.heartRateBpm / 16;
      for (let i = 0; i < 16; i++) {
        const frame = core.step(dt);
        assert.ok(frame, id);
        const codes = [...new Set(frame.segment)].filter(code => code > 0);
        for (const decode of [aha17FromCode, lv16FromCode]) {
          const ids = [...new Set(codes.map(decode))].sort((a, b) => a - b);
          assert.deepEqual(ids, [7, 8, 9, 10, 11, 12], id + ' phase ' + frame.phase);
        }
      }
      if (id === 'inferior-rwma') {
        core.setInput({ ...input, probe: nudgedControl(probe, 15, 0) });
        const oblique = core.step(dt);
        assert.ok(oblique);
        const codes = new Set(oblique.segment);
        assert.ok(codes.has(4) && codes.has(9), 'A manual oblique cut can cross basal and mid myocardium');
      }
    } finally {
      core.dispose();
    }
  }
});

test('from a window off the LV axis (left lateral, inspiration) the two-chamber preset still holds its view', () => {
  // turned 64° about the shaft of an A4C aimed from off the axis, the plane missed the apex and the mitral valve: the
  // preset, the view's own reference, scored 31-59 in nine cases of ten. It now turns about the axis from that window
  const patient = { ...REST_PATIENT, respiration: 'inspiration' as const };
  for (const { id } of CASE_INPUTS) {
    const input = baseInput({ quality: 'low', patient });
    const core = new SimulatorCore(loadCaseById(id), input);
    try {
      core.step(0.02);
      const res = core.request({ kind: 'canonicalControl', viewId: 'a2c' });
      assert.ok(res?.kind === 'canonicalControl');
      core.setInput({ ...input, probe: res.control, settings: { ...input.settings, depthCm: 16 } });
      const scores: number[] = [];
      let last = core.lastView;
      for (let i = 0; i < 30; i++) {
        core.step(0.033);
        const a = core.lastView!;
        if (a === last || i < 8) {
          last = a;
          continue;
        }
        last = a;
        assert.equal(a.bestViewId, 'a2c', id);
        scores.push(a.perView.find((p) => p.id === 'a2c')!.score);
      }
      scores.sort((x, y) => x - y);
      assert.ok(scores.length >= 3, id);
      assert.ok(scores[scores.length >> 1]! >= 65, `${id}: ${scores.join(' ')}`);
    } finally {
      core.dispose();
    }
  }
});
