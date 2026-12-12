import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { loadCaseById } from '@/cases';
import { baseInput } from './baseInput';
import type { SimInput, SimOutput } from './protocol';
import { SimulatorCore } from './simulatorCore';

function frozenCore(modality: SimInput['modality'], viewId: string) {
  const live = baseInput({ modality, rendererBackend: 'procedural', quality: 'low' });
  const core = new SimulatorCore(loadCaseById('normal-excellent-window'), live);
  const ctrl = core.request({ kind: 'canonicalControl', viewId });
  let inp: SimInput = { ...live, probe: ctrl?.kind === 'canonicalControl' ? ctrl.control : live.probe };
  const tick = (n: number) => {
    for (let i = 0; i < n; i++) {
      const o = core.step(1 / 30);
      if (o) core.recycle(o.rgba);
    }
  };
  const set = (next: SimInput) => {
    inp = next;
    core.setInput(inp);
  };
  const show = (cineOffset: number): SimOutput => {
    core.setInput({ ...inp, frozen: true, cineOffset });
    const o = core.step(1 / 30)!;
    core.recycle(o.rgba);
    return o;
  };
  set(inp);
  return { core, tick, set, show, input: () => inp };
}

describe('A frozen strip bounds the cine it is reviewed on (cineFirst)', () => {
  it('M-mode after an M-line move: every reviewable frame draws the strip, and TD/TS and the loop stay on it', () => {
    const c = frozenCore('m-mode', 'plax');
    c.tick(200);
    c.set({ ...c.input(), cursorThetaRad: c.input().cursorThetaRad + 0.03 });
    c.tick(30);
    const f0 = c.show(0);
    const first = f0.cineFirst;
    assert.ok(first !== undefined && first < 0 && first > 1 - f0.cineLength, `bound ${first}`);
    const head = f0.strip.headTimeS!;
    const span = f0.strip.secondsPerColumn * f0.strip.columns;
    for (let off = first; off <= 0; off++) {
      const o = c.show(off);
      assert.equal(o.strip.kind, 'm-mode', `strip drawn at offset ${off}`);
      assert.ok(o.timeS >= head - span - 1e-6, `offset ${off} on the sweep`);
    }
    // the frame just before the bound belongs to the acquisition before the move: no strip there
    assert.equal(c.show(first - 1).strip.kind, null);
    if (f0.cineLoop) assert.ok(f0.cineLoop.first >= first);
    for (const target of ['ed', 'es'] as const) {
      const r = c.core.request({ kind: 'cinePhaseJump', target });
      assert.ok(r?.kind === 'cinePhaseJump' && r.offset >= first, `${target} at ${r?.kind === 'cinePhaseJump' ? r.offset : '?'}`);
    }
    c.core.dispose();
  });

  it('PW: the bound is one sweep back; 2D has none', () => {
    const c = frozenCore('pw', 'a4c');
    c.tick(240);
    const f0 = c.show(0);
    const head = f0.strip.headTimeS!;
    const span = f0.strip.secondsPerColumn * f0.strip.columns;
    const first = f0.cineFirst!;
    assert.ok(first > 1 - f0.cineLength);
    assert.ok(c.show(first).timeS >= head - span - 1e-6);
    assert.ok(c.show(first - 1).timeS < head - span);
    for (const target of ['ed', 'es'] as const) {
      const r = c.core.request({ kind: 'cinePhaseJump', target });
      assert.ok(r?.kind === 'cinePhaseJump' && r.offset >= first);
    }
    c.set({ ...c.input(), modality: '2d' });
    c.tick(40);
    assert.equal(c.show(0).cineFirst, undefined);
    c.core.dispose();
  });
});
