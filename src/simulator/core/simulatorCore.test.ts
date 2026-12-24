import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { loadCaseById } from '@/cases';
import { REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { nudgedControl } from '@/simulator/probe/pose';
import { baseInput } from './baseInput';
import type { CineBuffer } from './cineBuffer';
import { SimulatorCore } from './simulatorCore';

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
});
