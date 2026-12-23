import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';
import { loadCaseById } from '@/cases';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { computeHeartPose } from '@/simulator/anatomy/heartPose';
import { mitralFreeEdge } from '@/simulator/anatomy/mitralValve';
import { loadRoderoVolume } from '@/simulator/anatomy/roderoAsset';
import { makeSample, Structure } from '@/simulator/anatomy/tissue';
import { MITRAL_SECTORS, mitralWarpPoint, volumeHeart, type MitralWarp } from '@/simulator/anatomy/volumeHeart';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { baseInput } from '@/simulator/core/baseInput';
import { SimulatorCore } from '@/simulator/core/simulatorCore';
import { beamFrameFromPose, poseFromControl } from '@/simulator/probe/pose';
import { ProceduralSliceRenderer } from '@/simulator/renderer/procedural/sliceRenderer';
import { scenePhysicsFor } from '@/simulator/renderer/scenePhysics';
import { allocPolarFrame, DEFAULT_ACQUISITION, polarSpecFor } from '@/simulator/renderer/types';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';

const fetchAsset = async (path: string) =>
  Uint8Array.from(await readFile(new URL('../../../public/' + path, import.meta.url))).buffer;

test('a mitral preset selected during CT loading reaches its own native plane', async () => {
  let release!: () => void;
  const gate = new Promise<void>((resolve) => { release = resolve; });
  const input = baseInput({ anatomy: 'rodero', rendererBackend: 'procedural', quality: 'low' });
  const core = new SimulatorCore(loadCaseById('mitral-stenosis-severe'), input, {
    fetchAsset: async (path) => { await gate; return fetchAsset(path); },
  });
  try {
    const req = { kind: 'canonicalControl', viewId: 'psax-mv' } as const;
    const initial = core.request(req);
    const pending = core.requestForDisplay(req);
    release();
    const native = await pending;
    assert.equal(native?.kind, 'canonicalControl');
    assert.notDeepEqual(native, initial);
    assert.deepEqual(native, core.request(req));
  } finally {
    release();
    core.dispose();
  }
});

test('the CT mitral saddle retains its rim height and has a single height at the centre', () => {
  const sectors = new Float64Array(MITRAL_SECTORS * 4);
  for (let i = 0; i < MITRAL_SECTORS; i++) {
    const angle = -Math.PI + (i + 0.5) * 2 * Math.PI / MITRAL_SECTORS;
    sectors.set([1.5, 0.4 * Math.cos(angle), 1.8, 1.1 - 0.3 * Math.sin(angle)], 4 * i);
  }
  const warp: MitralWarp = { sectors, centre: [0, 0, 0, 0], centreHeights: [0, 1.1] };
  for (const depth of [0, 1.5]) {
    let lo = Infinity, hi = -Infinity;
    for (let i = 0; i < MITRAL_SECTORS; i++) {
      const angle = -Math.PI + (i + 0.5) * 2 * Math.PI / MITRAL_SECTORS;
      const x = Math.cos(angle), y = Math.sin(angle);
      const mapped: [number, number, number] = [0, 0, 0];
      mitralWarpPoint(warp, x * 0.005, y * 0.005, depth, 0, 0, depth, mapped);
      lo = Math.min(lo, mapped[2]); hi = Math.max(hi, mapped[2]);
      const hinge = sectors[4 * i + 1]!;
      mitralWarpPoint(warp, x * 1.5, y * 1.5, hinge, 0, 0, hinge, mapped);
      assert.ok(Math.abs(mapped[2] - sectors[4 * i + 3]!) < 1e-6);
    }
    assert.ok(hi - lo < 0.001, 'artificial axial seam at depth ' + depth);
  }
});

test('the posterior P2 free edge lies on the displayed CT leaflet at peak early inflow', async () => {
  const volume = await loadRoderoVolume(fetchAsset);
  for (const id of ['normal-excellent-window', 'mitral-stenosis-severe', 'pulmonary-hypertension-rv']) {
    const { heart, tables } = buildCaseModels(loadCaseById(id), REST_PATIENT);
    const ed = computeHeartPose(heart, cycleStateAt(tables, 0));
    const ct = volumeHeart(volume, heart, ed);
    const peak = (tables.timings.mitralOpenS + tables.timings.eAccelS) / tables.rrS;
    const pose = computeHeartPose(heart, cycleStateAt(tables, peak));
    const tip: [number, number, number] = [0, 0, 0];
    mitralFreeEdge(pose.valves.mitral, 1, 0, tip);
    tip[0] += pose.swingX;
    const p = ct.mitralImagingPoint(pose, tip);
    const hit = makeSample();
    assert.ok(ct.classifier({ apparatus: pose, motion: { pose, endDiastole: ed } })(...p, hit));
    assert.equal(hit.structure, Structure.MitralPosterior, id);
  }
});

test('the clinical mitral preset images both leaflets through early filling in both hearts', async () => {
  for (const id of ['normal-excellent-window', 'mitral-stenosis-severe']) {
    for (const anatomy of ['analytic', 'rodero'] as const) {
      const c = loadCaseById(id);
      const input = baseInput({ anatomy, rendererBackend: 'procedural', quality: 'low', needStructure: true });
      const core = new SimulatorCore(c, input, { fetchAsset });
      try {
        if (anatomy === 'rodero') await core.roderoReady();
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
        assert.ok(filling >= 5 && both >= filling / 2, `${id} ${anatomy}: ${both}/${filling}`);
        assert.equal(core.lastView?.bestViewId, 'psax-mv');
        assert.deepEqual(core.request({ kind: 'canonicalControl', viewId: 'psax-mv' }), target);
      } finally {
        core.dispose();
      }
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
