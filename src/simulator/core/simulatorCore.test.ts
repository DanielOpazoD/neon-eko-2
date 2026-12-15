import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { describe, it } from 'node:test';
import { loadCaseById } from '@/cases';
import { REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { nudgedControl } from '@/simulator/probe/pose';
import { getViewTarget } from '@/simulator/windows/viewDefinitions';
import { baseInput } from './baseInput';
import type { CineBuffer } from './cineBuffer';
import { SimulatorCore } from './simulatorCore';

const fetchRodero = async (path: string): Promise<ArrayBuffer> =>
  Uint8Array.from(await readFile(new URL('../../../public/' + path, import.meta.url))).buffer;

function cineOf(core: SimulatorCore): CineBuffer {
  return (core as unknown as { cine: CineBuffer }).cine;
}

function stepLive(core: SimulatorCore, ticks: number): void {
  for (let i = 0; i < ticks; i++) {
    const out = core.step(1 / 30);
    if (out) core.recycle(out.rgba);
  }
}

describe('Temporal persistence invalidation on preset jumps and artifactOverrides', () => {
  it('sheds history across adjacent preset jumps (A4C↔A5C, PSAX-MV↔PSAX-PM, A4C↔RV-focused) while preserving smooth 3° drags', () => {
    const live = baseInput({ modality: '2d', rendererBackend: 'procedural', quality: 'low' });
    const settings = { ...live.settings, persistence: 0.6 };
    const core = new SimulatorCore(loadCaseById('normal-excellent-window'), { ...live, settings });
    try {
      const aim = (viewId: string) => {
        const r = core.request({ kind: 'canonicalControl', viewId });
        assert.ok(r?.kind === 'canonicalControl');
        return r.control;
      };
      const a4c = aim('a4c');
      const a5c = aim('a5c');
      const rv = aim('rv-focused');
      const mv = aim('psax-mv');
      const pm = aim('psax-pm');

      // Smooth 3° manual drag keeps persistence > 0
      core.setInput({ ...live, settings, probe: a4c });
      stepLive(core, 4);
      core.setInput({ ...live, settings, probe: nudgedControl(a4c, 3, 0) });
      stepLive(core, 1);
      assert.ok(cineOf(core).newest!.formation.persistence > 0, 'smooth 3° tilt keeps temporal persistence');

      // Adjacent preset jumps must cut persistence immediately to 0 (no ghosting)
      for (const [label, from, to] of [
        ['A4C -> A5C', a4c, a5c],
        ['A4C -> RV-focused', a4c, rv],
        ['PSAX-MV -> PSAX-PM', mv, pm],
      ] as const) {
        core.setInput({ ...live, settings, probe: from });
        stepLive(core, 4);
        assert.ok(cineOf(core).newest!.formation.persistence > 0, `${label}: settled before jump`);
        core.setInput({ ...live, settings, probe: to });
        stepLive(core, 1);
        assert.equal(cineOf(core).newest!.formation.persistence, 0, `${label}: must shed persistence on jump`);
        stepLive(core, 2);
        assert.ok(cineOf(core).newest!.formation.persistence > 0, `${label}: persistence resumes after jump`);
      }
    } finally {
      core.dispose();
    }
  });

  it('sheds temporal persistence immediately when toggling artifactOverrides', () => {
    const live = baseInput({ modality: '2d', rendererBackend: 'procedural', quality: 'low' });
    const settings = { ...live.settings, persistence: 0.6 };
    const core = new SimulatorCore(loadCaseById('normal-excellent-window'), { ...live, settings });
    try {
      stepLive(core, 4);
      assert.ok(cineOf(core).newest!.formation.persistence > 0);

      const overridden = { sideLobe: 0.6, mirror: 0.5, beamWidth: 0.4, clutter: 0.7 };
      core.setInput({ ...live, settings, artifactOverrides: overridden });
      stepLive(core, 1);
      assert.equal(cineOf(core).newest!.formation.persistence, 0, 'artifactOverrides enable sheds persistence');

      stepLive(core, 2);
      assert.ok(cineOf(core).newest!.formation.persistence > 0, 'persistence resumes under steady artifactOverrides');

      core.setInput({ ...live, settings, artifactOverrides: null });
      stepLive(core, 1);
      assert.equal(cineOf(core).newest!.formation.persistence, 0, 'artifactOverrides clear sheds persistence');
    } finally {
      core.dispose();
    }
  });
});

describe('Rodero preset alignment, requestForDisplay readiness, and focus: "mr" measurement aim', () => {
  const isMove = (h: string) => /^(Rota|Abanica|Rockea|Desliza)/.test(h);

  it('holds focus: "mr" in measurementAims so manipulation hints stay quiet while aiming at an eccentric MR jet', () => {
    const inp = baseInput({ rendererBackend: 'procedural', quality: 'low', patient: REST_PATIENT });
    const core = new SimulatorCore(loadCaseById('mvp-primary-mr'), inp);
    try {
      core.step(0.02);
      const mrRes = core.request({ kind: 'canonicalControl', viewId: 'a4c', focus: 'mr' });
      assert.ok(mrRes?.kind === 'canonicalControl');
      core.setInput({ ...inp, probe: mrRes.control });
      for (let i = 0; i < 6; i++) core.step(0.05);
      const held = core.lastView!;
      assert.deepEqual(
        held.hints.filter(isMove),
        [],
        `focus: 'mr' aim must suppress manipulation hints, got ${JSON.stringify(held.hints)}`,
      );
      // Guiding toward another view still overrides heldAimViewId
      core.setInput({ ...inp, probe: mrRes.control, hintViewId: 'a2c' });
      for (let i = 0; i < 6; i++) core.step(0.05);
      assert.ok(core.lastView!.hints.some(isMove), 'guiding to another view still emits manipulation hints');
    } finally {
      core.dispose();
    }
  });

  it('awaits roderoReady() in requestForDisplay for all Rodero-aware views (e.g. plax, subcostal-ivc, a4c)', async () => {
    let release!: () => void;
    const gate = new Promise<void>((r) => {
      release = r;
    });
    const inp = baseInput({ anatomy: 'rodero', rendererBackend: 'procedural', quality: 'low', patient: REST_PATIENT });
    const core = new SimulatorCore(loadCaseById('normal-excellent-window'), inp, {
      fetchAsset: async (path) => {
        await gate;
        return fetchRodero(path);
      },
    });
    try {
      for (const viewId of ['plax', 'subcostal-ivc', 'a4c'] as const) {
        const req = { kind: 'canonicalControl', viewId } as const;
        const beforeLoad = core.request(req);
        const pending = core.requestForDisplay(req);
        if (viewId === 'plax') release();
        const afterLoad = await pending;
        assert.equal(afterLoad?.kind, 'canonicalControl', viewId);
        assert.deepEqual(afterLoad, core.request(req), `${viewId}: matches loaded Rodero control`);
        if (viewId === 'plax') {
          assert.notDeepEqual(afterLoad, beforeLoad, 'plax waits for Rodero framing instead of returning analytic control');
        }
      }
    } finally {
      core.dispose();
    }
  });

  it('aligns Rodero la/ra/ivc landmarks, subcostal-ivc beam, plax/subcostal-4c presetReference, and supine a2c off-axis guard', async () => {
    const inp = baseInput({ anatomy: 'rodero', rendererBackend: 'procedural', quality: 'low', patient: REST_PATIENT });
    const core = new SimulatorCore(loadCaseById('normal-excellent-window'), inp, { fetchAsset: fetchRodero });
    try {
      await core.roderoReady();

      // 1. Rodero PLAX: registered in presetReference -> 0° plane error, no rocking hint, high score
      const plax = await core.requestForDisplay({ kind: 'canonicalControl', viewId: 'plax' });
      assert.ok(plax?.kind === 'canonicalControl');
      core.setInput({ ...inp, probe: plax.control, settings: { ...inp.settings, depthCm: 16 } });
      for (let i = 0; i < 6; i++) core.step(0.05);
      const plaxV = core.lastView!;
      assert.equal(plaxV.bestViewId, 'plax');
      assert.ok(plaxV.score >= 85, `Rodero plax score=${plaxV.score}`);
      assert.ok(plaxV.planeAngleDeg < 1, `Rodero plax planeAngle=${plaxV.planeAngleDeg}`);
      assert.deepEqual(plaxV.hints.filter(isMove), [], `Rodero plax hints=${JSON.stringify(plaxV.hints)}`);

      // 2. Rodero subcostal-4c: aligned la/ra + presetReference -> 0° plane error, no rotation/tilt hints
      const sc4 = await core.requestForDisplay({ kind: 'canonicalControl', viewId: 'subcostal-4c' });
      assert.ok(sc4?.kind === 'canonicalControl');
      const sc4Depth = Math.round(
        (getViewTarget('subcostal-4c').recommendedDepthRangeCm[0] +
          getViewTarget('subcostal-4c').recommendedDepthRangeCm[1]) /
          2,
      );
      core.setInput({ ...inp, probe: sc4.control, settings: { ...inp.settings, depthCm: sc4Depth } });
      for (let i = 0; i < 6; i++) core.step(0.05);
      const sc4V = core.lastView!;
      assert.equal(sc4V.bestViewId, 'subcostal-4c');
      assert.ok(sc4V.score >= 70, `Rodero subcostal-4c score=${sc4V.score}`);
      assert.ok(sc4V.planeAngleDeg < 1, `Rodero subcostal-4c planeAngle=${sc4V.planeAngleDeg}`);
      assert.ok(sc4V.visibleLandmarks.includes('la'), `Rodero subcostal-4c should see aligned la`);
      assert.deepEqual(sc4V.hints.filter(isMove), [], `Rodero subcostal-4c hints=${JSON.stringify(sc4V.hints)}`);

      // 3. Rodero subcostal-ivc: ivcOffset applied in canonicalBeam + ivc/hepatic-vein landmarks aligned
      const ivc = await core.requestForDisplay({ kind: 'canonicalControl', viewId: 'subcostal-ivc' });
      assert.ok(ivc?.kind === 'canonicalControl');
      core.setInput({ ...inp, probe: ivc.control, settings: { ...inp.settings, depthCm: 17 } });
      for (let i = 0; i < 6; i++) core.step(0.05);
      const ivcV = core.lastView!;
      assert.equal(ivcV.bestViewId, 'subcostal-ivc');
      assert.ok(ivcV.score >= 85, `Rodero subcostal-ivc score=${ivcV.score}`);
      assert.ok(ivcV.planeAngleDeg < 1, `Rodero subcostal-ivc planeAngle=${ivcV.planeAngleDeg}`);
      assert.ok(
        ivcV.visibleLandmarks.includes('ivc') && ivcV.visibleLandmarks.includes('hepatic-vein'),
        `Rodero subcostal-ivc visible=${JSON.stringify(ivcV.visibleLandmarks)}`,
      );
      assert.deepEqual(ivcV.hints.filter(isMove), [], `Rodero subcostal-ivc hints=${JSON.stringify(ivcV.hints)}`);

      // 4. Rodero a2c supine: off-axis guard avoids rotating 64° off an off-axis A4C
      const supine = { ...REST_PATIENT, position: 'supine' as const };
      core.setInput({ ...inp, patient: supine });
      const a2cSup = await core.requestForDisplay({ kind: 'canonicalControl', viewId: 'a2c' });
      assert.ok(a2cSup?.kind === 'canonicalControl');
      core.setInput({ ...inp, patient: supine, probe: a2cSup.control, settings: { ...inp.settings, depthCm: 16 } });
      for (let i = 0; i < 6; i++) core.step(0.05);
      const a2cV = core.lastView!;
      assert.equal(a2cV.bestViewId, 'a2c');
      assert.ok(a2cV.score >= 60, `Rodero a2c supine score=${a2cV.score}`);

      // 5. New session clears Rodero presetReferences
      core.setInput({ ...inp, patient: REST_PATIENT, probe: sc4.control, sessionEpoch: 1, settings: { ...inp.settings, depthCm: sc4Depth } });
      for (let i = 0; i < 6; i++) core.step(0.05);
      assert.ok(core.lastView!.planeAngleDeg > 5, 'new session clears Rodero subcostal-4c presetReference');
    } finally {
      core.dispose();
    }
  });
});
