import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { loadCaseById } from '@/cases';
import { baseInput } from './baseInput';
import type { SimInput, SimOutput } from './protocol';
import { SimulatorCore } from './simulatorCore';
import { nudgedControl } from '@/simulator/probe/pose';
import { spectralDefaultsFor } from '@/simulator/doppler/spectral/spectrum';
import { stripTimeAtX } from '@/ui/display/measurementGeometry';
import { reprojectStripGeometry } from '@/ui/display/measurementPlacement';
import { cineOffsetAtX, ecgLayoutOf, ecgX } from '@/ui/ecgTrace';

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

describe('Live probe movement keeps the sweep but changes its measurement history', () => {
  for (const modality of ['pw', 'cw', 'tdi', 'm-mode', 'cmm'] as const) {
    it(`${modality} rejects pre-move samples even between 2D ticks`, () => {
      const c = frozenCore(modality, 'a4c');
      const { core } = c;
      try {
        if (modality === 'pw') {
          c.tick(5);
          const aim = core.request({ kind: 'autoDopplerTarget', target: 'mitral-inflow' });
          assert.ok(aim?.kind === 'autoDopplerTarget' && aim.result.ok);
          c.set({ ...c.input(), cursorThetaRad: aim.result.thetaRad, gateDepthCm: aim.result.rCm });
        }
        for (let k = 0; k < 20; k++) core.step(0.1, false, { render2d: false });
        const before = core.step(1 / 30)!;
        assert.ok(before.strip.hasCompleteBeat);
        const measure = () => core.request({ kind: 'autoMeasureStrip', target: 'mitral-inflow' });
        if (modality === 'pw') {
          const result = measure();
          assert.ok(result?.kind === 'autoMeasureStrip' && result.result.ok);
        }
        const { head, cols } = core.spectralStrip;
        const old = (head + cols - 16) % cols;
        const column = (frame: SimOutput) => {
          const rgba = new Uint32Array(frame.rgba);
          return Array.from({ length: frame.strip.height }, (_, y) => rgba[(frame.strip.y + y) * frame.width + old]);
        };
        assert.ok(core.spectralStrip.sampleTimeS[old]! > 0);
        c.set({ ...c.input(), probe: nudgedControl(c.input().probe, 0.22, 3) });
        const moved = core.step(0.01)!;
        assert.equal(moved.strip.kind, before.strip.kind);
        assert.ok(moved.strip.acquisitionId! > before.strip.acquisitionId!);
        assert.equal(moved.acquisition?.stripAcquisitionId, moved.strip.acquisitionId);
        assert.deepEqual(column(moved), column(before));
        assert.ok(core.spectralStrip.head > head);
        assert.equal(moved.strip.hasCompleteBeat, false);
        assert.equal(core.spectralStrip.sampleTimeS[old], 0);
        assert.ok(moved.strip.positionSinceS! > before.strip.headTimeS!);
        const frozen = c.show(0);
        assert.equal(frozen.cineFirst, 0);
        assert.ok(Number.isNaN(frozen.stripEvidence!.phase[old]));
        if (modality === 'pw') {
          const result = measure();
          assert.ok(result?.kind === 'autoMeasureStrip' && !result.result.ok);
          assert.equal(result.result.reason, 'incomplete-beat');
          assert.equal(core.request({ kind: 'autoTrace', x0: old, x1: old + 5 }), null);
        }
      } finally {
        core.dispose();
      }
    });
  }
});

describe('A frozen strip bounds the cine it is reviewed on (cineFirst)', () => {
  it('M-mode after an M-line move: every reviewable frame draws the strip, and TD/TS and the loop stay on it', () => {
    const c = frozenCore('m-mode', 'plax');
    c.tick(200);
    c.set({ ...c.input(), cursorThetaRad: c.input().cursorThetaRad + 0.03 });
    c.tick(30);
    const f0 = c.show(0);
    const first = f0.cineFirst;
    assert.ok(first !== undefined && first < 0 && first > 1 - f0.cineLength, `bound ${first}`);
    const oldestReviewable = c.show(first);
    assert.equal(f0.cineWindow.reviewStartS, oldestReviewable.timeS, 'reviewStartS matches cineFirst frame time');
    assert.ok(
      f0.cineWindow.startS < f0.cineWindow.reviewStartS!,
      'startS stays at the full cine oldest frame so isTimeInCineWindow stays intact',
    );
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

  it('PW at 100 mm/s: the bound is the oldest kept sweep\'s start; 2D has none', () => {
    const c = frozenCore('pw', 'a4c');
    c.set({ ...c.input(), spectral: { ...c.input().spectral, sweepSpeedMmPerS: 100 } });
    c.tick(240);
    const f0 = c.show(0);
    const span = f0.strip.secondsPerColumn * f0.strip.columns;
    const first = f0.cineFirst!;
    // three kept 1 s sweeps and the live one: 3-4 s of the 5.3 s cine
    assert.ok(first > 1 - f0.cineLength, `bound ${first} of ${f0.cineLength}`);
    const oldest = c.show(first);
    assert.equal(f0.cineWindow.reviewStartS, oldest.timeS, 'PW 100 mm/s reviewStartS matches oldest reviewable frame');
    assert.ok(f0.cineWindow.startS < f0.cineWindow.reviewStartS!, 'PW 100 mm/s startS remains full cine start');
    // Spectral cine playback uses reviewable frames over reviewStartS..endS (not full cineLength over startS..endS)
    const reviewable = 1 - first;
    const reviewSpanS = f0.cineWindow.endS - f0.cineWindow.reviewStartS!;
    const actualDt = reviewSpanS / (reviewable - 1);
    const frame2 = c.show(first + 1);
    assert.ok(Math.abs(actualDt - (frame2.timeS - oldest.timeS)) < 0.02, `review frame spacing ${actualDt}`);
    // a sweep shows the instants after one sweep back plus half a column, where its time wraps on the marker
    const edge = oldest.strip.headTimeS! - span + oldest.strip.secondsPerColumn / 2;
    assert.ok(oldest.strip.kind === 'spectral' && oldest.timeS > edge);
    assert.ok(f0.strip.headTimeS! - oldest.timeS > 3 * span - 0.1, 'three sweeps back');
    assert.ok(c.show(first - 1).timeS <= edge + 1e-6);
    for (const target of ['ed', 'es'] as const) {
      const r = c.core.request({ kind: 'cinePhaseJump', target });
      assert.ok(r?.kind === 'cinePhaseJump' && r.offset >= first);
    }
    c.set({ ...c.input(), modality: '2d' });
    c.tick(40);
    const f2d = c.show(0);
    assert.equal(f2d.cineFirst, undefined);
    assert.equal(f2d.cineWindow.reviewStartS, undefined);
    c.core.dispose();
  });
});

describe('A frozen strip scrolls back through its earlier sweeps with the cine', () => {
  it('PW mitral inflow at 50 mm/s: each kept sweep is drawn and read with its frames, and the live strip comes back', () => {
    const c = frozenCore('2d', 'a4c');
    c.tick(20);
    const tgt = c.core.request({ kind: 'autoDopplerTarget', target: 'mitral-inflow' });
    assert.ok(tgt?.kind === 'autoDopplerTarget' && tgt.result.ok);
    c.set({
      ...c.input(),
      modality: 'pw',
      cursorThetaRad: tgt.result.thetaRad,
      gateDepthCm: tgt.result.rCm,
      spectral: { ...spectralDefaultsFor('pw'), sweepSpeedMmPerS: 50, baselineShiftMps: tgt.result.recommendedBaselineShiftMps ?? 0.25 },
    });
    c.tick(240);
    const f0 = c.show(0);
    const liveHead = f0.strip.headTimeS!;
    const span = f0.strip.secondsPerColumn * f0.strip.columns;
    assert.ok(Math.abs(span - 2) < 1e-9);
    // three kept sweeps reach back over the whole 7.4 s duplex cine
    assert.equal(f0.cineFirst, 1 - f0.cineLength);
    const sweeps = new Map<number, { offset: number; strip: SimOutput['strip'] }>();
    for (let off = f0.cineFirst!; off <= 0; off++) {
      const o = c.show(off);
      assert.ok(o.strip.kind === 'spectral' && o.strip.headTimeS !== undefined, `strip at ${off}`);
      assert.ok(o.timeS >= o.strip.headTimeS - span - 1e-6, `frame ${off} on the sweep drawn`);
      if (o.strip.headTimeS !== liveHead) assert.equal(o.strip.headColumn, 0, 'a kept sweep is drawn whole');
      if (!sweeps.has(o.strip.headTimeS)) sweeps.set(o.strip.headTimeS, { offset: off, strip: o.strip });
    }
    const kept = [...sweeps.keys()].filter((h) => h !== liveHead).sort((a, b) => a - b);
    assert.ok(kept.length >= 2, `kept sweeps ${kept.join(', ')}`);
    // the kept sweeps follow one another by whole sweeps (2 s at 50 mm/s), the newest less than a sweep before the head
    for (const h of kept) {
      const n = (h - kept[0]!) / span;
      assert.ok(Math.abs(n - Math.round(n)) < 0.01, `sweep at ${h} on the 2 s grid from ${kept[0]}`);
      assert.ok(h < liveHead);
    }
    assert.ok(liveHead - kept[kept.length - 1]! < 2 * span);
    // an auto E/A on a kept sweep reads that sweep's beats; its caliper stands there and on no other sweep
    const older = sweeps.get(kept[0]!)!;
    const page = c.show(older.offset).strip;
    const res = c.core.request({ kind: 'autoMeasureStrip', target: 'mitral-inflow' });
    assert.ok(res?.kind === 'autoMeasureStrip' && res.result.ok && res.result.target === 'mitral-inflow', JSON.stringify(res));
    const tE = stripTimeAtX(page, res.result.e.xPx)!;
    assert.ok(tE <= page.headTimeS! + 1e-6 && tE >= page.headTimeS! - span - 1e-6, `E at ${tE} on ${page.headTimeS}`);
    const caliper = [{ x: res.result.e.xPx, y: page.y + page.height / 2 }];
    assert.ok(reprojectStripGeometry(caliper, page, page));
    assert.equal(reprojectStripGeometry(caliper, page, f0.strip), null);
    // live again after the unfreeze: the head goes on from where it stood
    c.set(c.input());
    const live = c.core.step(1 / 30)!;
    c.core.recycle(live.rgba);
    assert.ok(live.strip.headTimeS! >= liveHead && live.strip.headTimeS! - liveHead < 0.1);
    assert.equal(live.cineFirst, undefined);
    c.core.dispose();
  });
});

describe('A frame on a sweep boundary', () => {
  it('sits on the sweep where its time wraps (half a column after one sweep back), PW 50 mm/s on 868 columns', () => {
    const live = baseInput({ modality: 'pw', rendererBackend: 'procedural', quality: 'low' });
    const inp: SimInput = { ...live, display: { ...live.display, width: 868 }, spectral: { ...live.spectral, sweepSpeedMmPerS: 50 } };
    const core = new SimulatorCore(loadCaseById('normal-excellent-window'), inp);
    const ctrl = core.request({ kind: 'canonicalControl', viewId: 'a4c' });
    const at = { ...inp, probe: ctrl?.kind === 'canonicalControl' ? ctrl.control : inp.probe };
    core.setInput(at);
    for (let i = 0; i < 263; i++) {
      const o = core.step(1 / 30);
      if (o) core.recycle(o.rgba);
    }
    const show = (cineOffset: number): SimOutput => {
      core.setInput({ ...at, frozen: true, cineOffset });
      const o = core.step(1 / 30)!;
      core.recycle(o.rgba);
      return o;
    };
    const f0 = show(0);
    // frames on the 1/30 s grid at 4.000 and 6.000 s fall half a column after a kept sweep's start: the ECG playhead
    // drawn on their sweep picks them again (they read as offsets −50 and −14, the newer sweep's newest frames)
    const roundTrip = (off: number): number => {
      const o = show(off);
      const l = ecgLayoutOf(o, 'pw');
      return cineOffsetAtX(ecgX(o.cineWindow.frameS, l), l, o.cineWindow, o.cineLength);
    };
    assert.equal(roundTrip(-86), -86);
    assert.equal(roundTrip(-50), -50);
    const off: number[] = [];
    for (let o = f0.cineFirst!; o < 0; o++) {
      const r = show(o);
      const age = r.strip.headTimeS! - r.timeS;
      const spc = r.strip.secondsPerColumn;
      if (!(age >= -spc / 2 - 1e-6 && age < r.strip.secondsPerColumn * r.strip.columns - spc / 2 - 1e-6)) off.push(o);
    }
    assert.deepEqual(off, [], 'every frame lies within the time its sweep shows');
    core.dispose();
  });
});
