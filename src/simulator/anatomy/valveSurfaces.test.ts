import assert from 'node:assert/strict';
import test from 'node:test';
import { listCases, loadCaseById } from '@/cases';
import { dot, sub } from '@/core/vec3';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { beamFrameFromPose, poseFromControl } from '@/simulator/probe/pose';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import {
  aorticCuspDistance, aorticHit, aorticStiffness, AV_LATERAL_PROFILE_RADIUS, AV_PHI0,
} from './aorticValve';
import { buildCaseModels, REST_PATIENT } from './caseModels';
import { computeHeartPose, heartToTorso } from './heartModel';
import { sceneClassifier } from './sceneClassifier';
import { makeSample, Structure } from './tissue';

test('33A · aortic belly normals agree on both sides of each interior knot', () => {
  for (const id of ['normal-excellent-window', 'aortic-stenosis-severe']) {
    const { heart, tables } = buildCaseModels(loadCaseById(id), REST_PATIENT);
    const { aortic: av, root } = computeHeartPose(heart, cycleStateAt(tables, 0)).valves;
    assert.equal(av.open, 0);
    // At the cusp centre the closed crown is at annular height. Recover
    // the knots independently, then approach each from both sides.
    const sag = av.sag + 0.035 * (1 - aorticStiffness(av.thickness));
    for (const rn of [AV_LATERAL_PROFILE_RADIUS, 0.29]) {
      const r = (root.avR - 0.02) * rn;
      const t = (av.eH - av.cH) * (1 - rn) - sag * Math.sin(Math.PI * rn);
      aorticCuspDistance(av, root, t, r, AV_PHI0);
      assert.ok(aorticHit.d < 1e-10);
      const { nr, nt, frac } = aorticHit;
      for (const dr of [-1e-6, 1e-6]) {
        aorticCuspDistance(av, root, t, r + dr, AV_PHI0);
        assert.ok((frac - aorticHit.frac) * dr > 0);
        assert.ok(Math.hypot(nr - aorticHit.nr, nt - aorticHit.nt) < 1e-4, id);
      }
    }
  }
});

test('33A · both mitral leaflets enclose the lumen at peak E and a connected arc survives end ejection', () => {
  const h = 100, width = 2 * h + 1, step = 0.025;
  for (const { id } of listCases()) {
    const { heart, thorax, tables } = buildCaseModels(loadCaseById(id), REST_PATIENT);
    const control = canonicalControl(getViewTarget('psax-mv'), heart, thorax);
    const b = beamFrameFromPose(poseFromControl(thorax, control), 1);
    const { mitralOpenS, eAccelS, ejectionEndS } = tables.timings;
    for (const filling of [true, false]) {
      const time = filling ? mitralOpenS + eAccelS : ejectionEndS;
      const heartPose = computeHeartPose(heart, cycleStateAt(tables, time / tables.rrS));
      const classify = sceneClassifier({ heart, thorax, heartPose });
      const mv = heartPose.valves.mitral, sample = makeSample();
      const centre = sub(heartToTorso(heart.frame, {
        x: mv.cx + heartPose.swingX, y: mv.cy, z: mv.cz + (filling ? 1.4 : 0.55),
      }), b.origin);
      const mask = new Uint8Array(width * width);
      for (let i = 0; i < mask.length; i++) {
        const u = dot(centre, b.lateral) + (i % width - h) * step;
        const v = dot(centre, b.forward) + (Math.floor(i / width) - h) * step;
        classify(b.origin.x + u * b.lateral.x + v * b.forward.x,
          b.origin.y + u * b.lateral.y + v * b.forward.y,
          b.origin.z + u * b.lateral.z + v * b.forward.z, sample);
        const leaflet = sample.structure === Structure.MitralAnterior || sample.structure === Structure.MitralPosterior;
        mask[i] = Number(filling ? !leaflet : leaflet);
      }
      // Flood only the orifice in filling. At closure allow diagonal
      // neighbours on a thin oblique sheet and measure its lateral span.
      const neighbours = [-width, -1, 1, width];
      if (!filling) neighbours.push(-width - 1, -width + 1, width - 1, width + 1);
      let span = 0;
      for (let start = 0; start < mask.length; start++) {
        if (!mask[start] || (filling && start !== h * (width + 1))) continue;
        const queue = [start];
        mask[start] = 0;
        let min = width, max = 0;
        for (const i of queue) {
          const x = i % width;
          if (x === 0 || x === width - 1 || i < width || i >= mask.length - width) {
            assert.ok(!filling, id + ' · unbounded E lumen');
            continue;
          }
          min = Math.min(min, x);
          max = Math.max(max, x);
          for (const offset of neighbours) {
            const j = i + offset;
            if (mask[j]) { mask[j] = 0; queue.push(j); }
          }
        }
        span = Math.max(span, (max - min) * step);
      }
      assert.ok(span > 1.35, id + ' · span ' + span);
    }
  }
});
