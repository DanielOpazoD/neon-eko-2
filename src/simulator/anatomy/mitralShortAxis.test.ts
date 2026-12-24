import assert from 'node:assert/strict';
import test from 'node:test';
import { loadCaseById } from '@/cases';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { computeHeartPose } from '@/simulator/anatomy/heartPose';
import { Structure } from '@/simulator/anatomy/tissue';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { baseInput } from '@/simulator/core/baseInput';
import { SimulatorCore } from '@/simulator/core/simulatorCore';
import { beamFrameFromPose, poseFromControl } from '@/simulator/probe/pose';
import { ProceduralSliceRenderer } from '@/simulator/renderer/procedural/sliceRenderer';
import { scenePhysicsFor } from '@/simulator/renderer/scenePhysics';
import { allocPolarFrame, DEFAULT_ACQUISITION, polarSpecFor } from '@/simulator/renderer/types';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';

test('the clinical mitral preset images both leaflets through early filling in the analytic heart', () => {
  for (const id of ['normal-excellent-window', 'mitral-stenosis-severe']) {
    const c = loadCaseById(id);
    const input = baseInput({ anatomy: 'analytic', rendererBackend: 'procedural', quality: 'low', needStructure: true });
    const core = new SimulatorCore(c, input);
    try {
      const target = core.request({ kind: 'canonicalControl', viewId: 'psax-mv' });
      assert.ok(target?.kind === 'canonicalControl');
      core.setInput({ ...input, probe: target.control });
      let both = 0, filling = 0;
      for (let i = 0; i < 32; i++) {
        const frame = core.step(60 / c.rhythm.heartRateBpm / 32);
        if (!frame) continue;
        assert.ok(frame.acquisition);
        const marks = frame.acquisition.phaseMarks;
        if (frame.phase < marks.mitralOpen || frame.phase > marks.eEnd) continue;
        filling++;
        let anterior = 0, posterior = 0;
        for (const label of frame.structure) {
          if (label === Structure.MitralAnterior) anterior++;
          if (label === Structure.MitralPosterior) posterior++;
        }
        if (Math.min(anterior, posterior) >= 4) both++;
      }
      assert.ok(filling >= 5 && both >= filling / 2, `${id}: ${both}/${filling}`);
      assert.equal(core.lastView?.bestViewId, 'psax-mv');
      assert.deepEqual(core.request({ kind: 'canonicalControl', viewId: 'psax-mv' }), target);
    } finally {
      core.dispose();
    }
  }
});

test('the clinical mitral preset keeps the LV ring intact without systolic LA intrusion across all 11 cases and systolic-to-IVRT phases', () => {
  const renderer = new ProceduralSliceRenderer();
  const spec = polarSpecFor(DEFAULT_ACQUISITION, 'medium');
  const checks: ReadonlyArray<{ id: string; maxLaShare: number }> = [
    { id: 'normal-excellent-window', maxLaShare: 0.03 },
    { id: 'hfref-severe-mr', maxLaShare: 0.03 },
    { id: 'inferior-rwma', maxLaShare: 0.03 },
    { id: 'aortic-stenosis-severe', maxLaShare: 0.03 },
    { id: 'hocm-sam', maxLaShare: 0.04 },
    { id: 'mvp-primary-mr', maxLaShare: 0.03 },
    { id: 'pulmonary-hypertension-rv', maxLaShare: 0.03 },
    { id: 'pericardial-effusion-tamponade', maxLaShare: 0.03 },
    { id: 'aortic-regurgitation-severe', maxLaShare: 0.03 },
    { id: 'hfpef-concentric-lvh', maxLaShare: 0.03 },
    { id: 'mitral-stenosis-severe', maxLaShare: 0.16 },
  ];
  for (const { id, maxLaShare } of checks) {
    const c = loadCaseById(id);
    const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
    const ctrl = canonicalControl(getViewTarget('psax-mv'), heart, thorax);
    const t = tables.timings;
    const bm = beamFrameFromPose(poseFromControl(thorax, ctrl), 1);
    const frame = allocPolarFrame(spec);
    const phases = [
      (t.ejectionStartS + 0.65 * (t.ejectionEndS - t.ejectionStartS)) / tables.rrS,
      t.ejectionEndS / tables.rrS,
      Math.min((t.mitralOpenS - 0.005) / tables.rrS, 0.98),
    ];
    for (const ph of phases) {
      const hp = computeHeartPose(heart, cycleStateAt(tables, ph));
      renderer.render({ heart, thorax, heartPose: hp, physics: scenePhysicsFor(c, DEFAULT_ACQUISITION) }, bm, spec, ph, frame);
      let laCav = 0;
      let lvCav = 0;
      let infWall = 0;
      for (const s of frame.structure) {
        if (s === Structure.LaCavity) laCav++;
        else if (s === Structure.LvCavity) lvCav++;
        else if (s === Structure.LvWallInferior) infWall++;
      }
      const laShare = laCav / Math.max(1, laCav + lvCav);
      assert.ok(
        laShare <= maxLaShare,
        `${id} (phase=${ph.toFixed(2)}): LA cavity share ${(laShare * 100).toFixed(1)}% exceeded ${(maxLaShare * 100).toFixed(0)}% (la=${laCav}, lv=${lvCav})`,
      );
      assert.ok(infWall >= 120, `${id} (phase=${ph.toFixed(2)}): inferior LV myocardial wall must stay intact (got ${infWall} samples)`);
    }
  }
});
