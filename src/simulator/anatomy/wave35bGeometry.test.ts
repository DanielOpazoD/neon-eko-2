import assert from 'node:assert/strict';
import test from 'node:test';
import { loadCaseById } from '@/cases';
import { add, dot, scale, sub, type Vec3 } from '@/core/vec3';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { beamFrameFromPose, poseFromControl } from '@/simulator/probe/pose';
import { resolveClinicalAcquisition } from '@/simulator/windows/clinicalAcquisition';
import { buildCaseModels, REST_PATIENT } from './caseModels';
import { ROOT_TUBE_END_T, rootBend } from './classify/root';
import { torsoToHeart } from './heartFrame';
import { anchorsCached, computeHeartPose } from './heartModel';
import { mitralLeafletPoint } from './mitralValve';
import { sceneClassifier } from './sceneClassifier';
import { makeSample, Structure as S, Tissue, type TissueSample } from './tissue';

type Tables = ReturnType<typeof buildCaseModels>['tables'];
const earlyFilling = (t: Tables) => (t.timings.mitralOpenS + t.timings.eAccelS) / t.rrS;
const ejection = (share: number) => (t: Tables) =>
  (t.timings.ejectionStartS + share * (t.timings.ejectionEndS - t.timings.ejectionStartS)) / t.rrS;

/** Visit the plane a learner acquires, on a polar grid (cm), with the heart-frame point of every sample. */
function scan(id: string, view: string, phaseOf: (t: Tables) => number) {
  const { heart, thorax, tables } = buildCaseModels(loadCaseById(id), REST_PATIENT);
  const pose = computeHeartPose(heart, cycleStateAt(tables, phaseOf(tables)));
  const acq = resolveClinicalAcquisition(view, heart, thorax, tables);
  const b = beamFrameFromPose(poseFromControl(thorax, acq.control), 1);
  const classify = sceneClassifier({ heart, thorax, heartPose: pose }), s = makeSample();
  const half = (acq.sectorDeg * Math.PI) / 360, dr = 0.05, da = 0.005;
  const visit = (r0: number, fn: (s: TissueSample, p: Vec3, r: number, line: number, cell: number) => void) => {
    for (let line = 0; line * da <= 2 * half; line++) {
      const a = line * da - half;
      const u = add(scale(b.forward, Math.cos(a)), scale(b.lateral, Math.sin(a)));
      for (let r = r0; r < acq.depthCm; r += dr) {
        const p = add(b.origin, scale(u, r));
        classify(p.x, p.y, p.z, s);
        const h = torsoToHeart(heart.frame, p);
        fn(s, { x: h.x - pose.swingX, y: h.y, z: h.z }, r, line, r * dr * da);
      }
    }
  };
  return { heart, pose, visit };
}

const capsule = (p: Vec3, a: Vec3, b: Vec3, r: number) => {
  const d = sub(b, a), q = sub(p, a);
  const t = Math.max(0, Math.min(1, dot(q, d) / dot(d, d)));
  const e = sub(q, scale(d, t));
  return dot(e, e) < r * r;
};

test('35B · the pulmonary trunk divides into two branches inside the tube that the flow model perfuses', t => {
  for (const id of ['normal-excellent-window', 'pulmonary-hypertension-rv']) {
    const { heart, pose, visit } = scan(id, 'psax-av', ejection(0.5));
    const A = anchorsCached(heart), moved = (q: Vec3) => ({ ...q, z: q.z + pose.pvZ });
    let lumen = 0, perfused = 0, right = 0;
    visit(2, (s, p, _r, _line, cell) => {
      if (s.structure !== S.PulmonaryArtery || s.tissue !== Tissue.Blood) return;
      lumen += cell;
      const trunk = capsule(p, moved(A.rvotB), moved(A.paStj), A.paRootR) || capsule(p, moved(A.paStj), A.paEnd, A.paR);
      const left = capsule(p, A.paEnd, A.lpaEnd, A.lpaR);
      if (trunk || left || capsule(p, A.paEnd, A.rpaEnd, A.rpaR)) perfused += cell;
      // The right branch leaves the trunk posteriorly, over the aortic root.
      if (!trunk && !left && p.y < A.paEnd.y - 0.8 * A.paR) right += cell;
    });
    const report = JSON.stringify({ id, lumen, perfused: perfused / lumen, right });
    t.diagnostic(report);
    assert.ok(perfused / lumen > 0.88 && right > 0.4, report);
  }
});

test('35B · A2 fills as a straight leaflet and the rheumatic A2 as a dome', t => {
  const bow = (id: string) => {
    const { heart, tables } = buildCaseModels(loadCaseById(id), REST_PATIENT);
    const mv = computeHeartPose(heart, cycleStateAt(tables, earlyFilling(tables))).valves.mitral;
    const at = (share: number) => {
      const p = [0, 0, 0];
      mitralLeafletPoint(mv, 0, 0, share, p);
      return [(p[0]! - mv.cx) * mv.ux + (p[1]! - mv.cy) * mv.uy, p[2]!] as const;
    };
    const [u0, z0] = at(0), [u1, z1] = at(1), chord = Math.hypot(u1 - u0, z1 - z0);
    let towardsSeptum = -Infinity, towardsInflow = -Infinity;
    for (let i = 1; i < 20; i++) {
      const [u, z] = at(i / 20);
      const d = ((u - u0) * (z1 - z0) - (z - z0) * (u1 - u0)) / chord;
      towardsSeptum = Math.max(towardsSeptum, d);
      towardsInflow = Math.max(towardsInflow, -d);
    }
    return { id, towardsSeptum, towardsInflow };
  };
  for (const id of ['normal-excellent-window', 'hocm-sam', 'pulmonary-hypertension-rv']) {
    const b = bow(id);
    t.diagnostic(JSON.stringify(b));
    assert.ok(b.towardsInflow < 0.2, JSON.stringify(b));
  }
  const ms = bow('mitral-stenosis-severe');
  t.diagnostic(JSON.stringify(ms));
  assert.ok(ms.towardsSeptum > 0.28 && ms.towardsInflow < 0.02, JSON.stringify(ms));
});

test('35B · the prolapsing scallop already recurves towards A2 in mid to late systole', t => {
  const { pose, visit } = scan('mvp-primary-mr', 'plax', ejection(0.72));
  const mv = pose.valves.mitral, a2: Vec3[] = [], p2: Vec3[] = [];
  let height = 0;
  visit(3, (s, p) => {
    if (s.structure === S.MitralAnterior) a2.push(p);
    if (s.structure !== S.MitralPosterior) return;
    p2.push(p);
    height = Math.max(height, mv.cz - p.z);
  });
  let gap = Infinity;
  for (const p of p2) for (const q of a2) {
    const d = sub(p, q);
    gap = Math.min(gap, Math.sqrt(dot(d, d)));
  }
  const report = JSON.stringify({ height, gap });
  t.diagnostic(report);
  // It stays above the annular plane while its margin returns; the regurgitant slit remains open.
  assert.ok(height > 1 && gap > 0.15 && gap < 0.9, report);
});

test('35B · the root turns above the sinus belly and meets the arch at its own displacement', () => {
  for (let t = 0; t <= 1.33; t += 0.01) assert.equal(rootBend(t), 0);
  for (let t = 1.34; t <= 2; t += 0.01) assert.ok(rootBend(t) > rootBend(t - 0.01));
  // aorticArch.ts starts the tube one whole AV_B vector behind the axis. Any other end leaves a step at the STJ.
  assert.equal(rootBend(ROOT_TUBE_END_T), 1);
  assert.ok((rootBend(2) - rootBend(2 - 1e-5)) / 1e-5 < 1e-3 && rootBend(1.33 + 1e-5) / 1e-5 < 1e-3);
});

test('35B · the regurgitant cusps are thin sheets at end diastole and keep their pockets', t => {
  const { visit } = scan('aortic-regurgitation-severe', 'plax', () => 0);
  let cusps = 0;
  visit(3, (s, _p, _r, _line, cell) => { if (s.structure === S.AorticValve) cusps += cell; });
  t.diagnostic(JSON.stringify({ cusps }));
  assert.ok(cusps > 0.1 && cusps < 0.5, JSON.stringify({ cusps }));
});
