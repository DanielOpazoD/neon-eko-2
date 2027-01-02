import assert from 'node:assert/strict';
import { test } from 'node:test';
import { listCases, loadCaseById } from '@/cases';
import { dot, radToDeg } from '@/core/vec3';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { beamFrameFromPose, poseFromControl } from '@/simulator/probe/pose';
import { sliceHalfWidthCm } from '@/simulator/renderer/acoustic/beamWidth';
import { ProceduralSliceRenderer } from '@/simulator/renderer/procedural/sliceRenderer';
import { scenePhysicsFor } from '@/simulator/renderer/scenePhysics';
import { allocPolarFrame, DEFAULT_ACQUISITION, polarSpecFor } from '@/simulator/renderer/types';
import { expectedTransmission, SHADOW_TRANSMISSION_SHARE } from '@/simulator/view-recognition/viewQuality';
import { clinicalFraming, resolveClinicalAcquisition } from '@/simulator/windows/clinicalAcquisition';
import { buildCaseModels, REST_PATIENT } from './caseModels';
import { classifyHeart, computeHeartPose, heartLandmarks, heartToTorso, torsoToHeart, type HeartPose } from './heartModel';
import { makeSample, Structure as S, Tissue } from './tissue';

type Models = ReturnType<typeof buildCaseModels>;
type Cut = ReturnType<typeof plane>;

const SUPINE = { ...REST_PATIENT, position: 'subcostal-supine' } as const;
const LINES = 128, SAMPLES = 192;
const isLv = (s: number) => s === S.LvCavity || (s >= S.LvWallSeptal && s < S.RvWall && s !== S.RvCavity);

function plane({ heart, thorax, tables }: Models, view: string) {
  const a = resolveClinicalAcquisition(view, heart, thorax, tables);
  return { ...a, beam: beamFrameFromPose(poseFromControl(thorax, a.control)) };
}

/** Visit the acquired fan: heart sample, polar position and area of each cell, and a probe `out` cm off the plane. */
function visit(
  { heart }: Models, cut: Cut, pose: HeartPose,
  each: (s: S, tissue: Tissue, line: number, r: number, area: number, off: (out: number) => S) => void,
) {
  const { origin: o, forward: f, lateral: l, normal: n } = cut.beam;
  const q = makeSample();
  const da = cut.sectorDeg * Math.PI / 180 / LINES, dr = cut.depthCm / SAMPLES;
  for (let i = 0; i < LINES; i++) {
    const th = (i + 0.5) * da - cut.sectorDeg * Math.PI / 360;
    for (let j = 0; j < SAMPLES; j++) {
      const r = (j + 0.5) * dr, u = r * Math.cos(th), v = r * Math.sin(th);
      const at = (out: number): S => {
        const p = torsoToHeart(heart.frame, {
          x: o.x + u * f.x + v * l.x + out * n.x,
          y: o.y + u * f.y + v * l.y + out * n.y,
          z: o.z + u * f.z + v * l.z + out * n.z,
        });
        return classifyHeart(heart, pose, p.x, p.y, p.z, q) ? q.structure : S.None;
      };
      const s = at(0);
      if (s) each(s, q.tissue, i, r, r * dr * da, at);
    }
  }
}

const poseAt = ({ heart, tables }: Models, s: number) => computeHeartPose(heart, cycleStateAt(tables, s / tables.rrS));

test('37A · dilated PLAX keeps the whole LV wall and opens the ascending aorta on the right', t => {
  for (const [id, aorta] of [['aortic-regurgitation-severe', 5.5], ['hfref-severe-mr', 7], ['mvp-primary-mr', 6]] as const) {
    const m = buildCaseModels(loadCaseById(id), REST_PATIENT);
    const cut = plane(m, 'plax');
    for (const time of [0, m.tables.timings.ejectionEndS]) {
      let clipped = 0, ascending = 0;
      visit(m, cut, poseAt(m, time), (s, _tissue, line, _r, area) => {
        if (line === 0 && isLv(s)) clipped++;
        if (s === S.AscendingAorta) ascending += area;
      });
      t.diagnostic(`${id} @${time.toFixed(2)}s: LV clip ${clipped}, ascending ${ascending.toFixed(1)} cm²`);
      assert.equal(clipped, 0, `${id}: PLAX cuts the LV`);
      assert.ok(ascending > aorta, `${id}: ${ascending} cm² of ascending aorta`);
    }
  }
  assert.equal(clinicalFraming('plax', loadCaseById('normal-excellent-window').anatomy).sectorDeg, 80);
});

test('37A · the supine subcostal cut keeps the LV cavity at end systole and the root out', t => {
  for (const id of ['mitral-stenosis-severe', 'hocm-sam', 'hfpef-concentric-lvh']) {
    const m = buildCaseModels(loadCaseById(id), SUPINE);
    const cut = plane(m, 'subcostal-4c');
    let lv = 0, root = 0;
    visit(m, cut, poseAt(m, m.tables.timings.ejectionEndS), (s, _tissue, _line, _r, area) => {
      if (s === S.LvCavity) lv += area;
      if (s === S.AorticRoot || s === S.AorticValve) root += area;
    });
    const share = lv / (cut.depthCm ** 2 * cut.sectorDeg * Math.PI / 360);
    t.diagnostic(`${id}: LV ${(100 * share).toFixed(1)} % of the sector at ES`);
    assert.ok(share > 0.04, `${id}: ${share}`);
    assert.equal(root, 0, id);
  }
});

const renderer = new ProceduralSliceRenderer();

for (const { id } of listCases()) {
  test(`37A · ${id} · open arch, clear crux and two pulmonary branches`, t => {
    const c = loadCaseById(id);
    const m = buildCaseModels(c, REST_PATIENT);
    const { heart, thorax, tables } = m;
    const { ejectionStartS, ejectionEndS } = tables.timings;
    const ed = poseAt(m, 0), es = poseAt(m, ejectionEndS);

    // Suprasternal: the landmark plane itself, with a short turn that holds the ascending limb.
    const ssn = plane(m, 'suprasternal-arch');
    const own = beamFrameFromPose(poseFromControl(thorax, ssn.baseControl)).normal;
    const turned = radToDeg(Math.acos(Math.min(1, Math.abs(dot(own, ssn.beam.normal)))));
    let ascending = 0, border = 0;
    visit(m, ssn, ed, (s, tissue, line, _r, area) => {
      if (s !== S.AscendingAorta) return;
      ascending += area;
      if (line === 0 && tissue === Tissue.Blood) border++;
    });
    const share = ascending / (ssn.depthCm ** 2 * ssn.sectorDeg * Math.PI / 360);
    t.diagnostic(`SSN ${turned.toFixed(2)}°, steer ${ssn.steerDeg}°, ascending ${(100 * share).toFixed(1)} %, border ${border}`);
    assert.ok(turned < 0.5 && Math.abs(ssn.steerDeg) <= 5, `${id}: SSN leaves its plane`);
    assert.ok(share > 0.07, `${id}: ${share} of the sector is ascending aorta`);

    // RV-focused: no aortic ring inside the slice over the atria, the LV wall whole, and the RV out of shadow.
    const rv = plane(m, 'rv-focused');
    for (const pose of [ed, es]) {
      let ring = 0, clip = 0;
      visit(m, rv, pose, (s, _tissue, line, r, area, off) => {
        if (s === S.AorticRoot || s === S.AorticValve || s === S.AscendingAorta) ring += area;
        if (line === LINES - 1 && isLv(s)) clip++;
        if (s !== S.LaCavity && s !== S.RaCavity) return;
        const half = sliceHalfWidthCm(r);
        if ([-half, half].some(out => {
          const o = off(out);
          return o === S.AorticRoot || o === S.AorticValve;
        })) ring += area;
      });
      const settings = { ...DEFAULT_ACQUISITION, depthCm: rv.depthCm, sectorDeg: rv.sectorDeg, frequencyMHz: rv.frequencyMHz };
      const spec = polarSpecFor(settings, 'high'), frame = allocPolarFrame(spec);
      const physics = scenePhysicsFor(c, settings);
      renderer.render({ heart, thorax, heartPose: pose, physics }, rv.beam, spec, 0, frame);
      const mark = heartToTorso(heart.frame, heartLandmarks(heart).find(l => l.id === 'rv')!.p);
      const d = { x: mark.x - rv.beam.origin.x, y: mark.y - rv.beam.origin.y, z: mark.z - rv.beam.origin.z };
      const u = dot(d, rv.beam.forward), v = dot(d, rv.beam.lateral), r = Math.hypot(u, v);
      const line = Math.floor((Math.atan2(v, u) / spec.sectorRad + 0.5) * spec.lines);
      const seen = frame.transmission[line * spec.samples + Math.floor(r / spec.depthCm * spec.samples)]! /
        expectedTransmission(r, settings.frequencyMHz, settings.harmonics, physics.windowAttenuation, thorax.chestWall);
      t.diagnostic(`RV-focused ring ${ring.toFixed(2)} cm², right clip ${clip}, RV transmission ${seen.toFixed(2)}`);
      assert.ok(ring < 0.15, `${id}: ${ring} cm² of aortic ring at the crux`);
      assert.ok(clip <= 4, `${id}: ${clip} samples of the LV leave on the right`);
      assert.ok(seen > SHADOW_TRANSMISSION_SHARE, `${id}: the RV lies in shadow (${seen})`);
    }

    // PSAX-AV: some arc beyond the carina crosses two separate pulmonary lumens, and the valve stays in the plane.
    const av = plane(m, 'psax-av');
    const runs = Array.from({ length: SAMPLES }, () => ({ last: -9, width: 0, branches: 0 }));
    let valve = 0;
    visit(m, av, poseAt(m, (ejectionStartS + ejectionEndS) / 2), (s, tissue, line, r) => {
      if (s === S.AorticValve) valve++;
      if (s !== S.PulmonaryArtery || tissue !== Tissue.Blood) return;
      const arc = runs[Math.floor(r / av.depthCm * SAMPLES)]!;
      arc.width = line - arc.last > 1 ? 1 : arc.width + 1;
      if (arc.width === 3) arc.branches++;
      arc.last = line;
    });
    const forked = runs.filter(a => a.branches >= 2).length * av.depthCm / SAMPLES;
    t.diagnostic(`PSAX-AV: two pulmonary lumens over ${forked.toFixed(2)} cm`);
    assert.ok(valve > 0, `${id}: no aortic valve`);
    assert.ok(forked > 0.4, `${id}: the pulmonary fork spans ${forked} cm`);
  });
}
