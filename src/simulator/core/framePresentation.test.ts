import assert from 'node:assert/strict';
import test from 'node:test';
import { loadCaseById } from '@/cases';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { colorBoxForView, DEFAULT_COLOR } from '@/simulator/doppler/color/colorDoppler';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import { simulatedGpuFactory } from '@/simulator/renderer/gpu/simulatedGl';
import { nudgedControl } from '@/simulator/probe/pose';
import { buildScanLut, computeSectorMapping, scanConvertLut } from '@/simulator/renderer/scanConvert';
import { baseInput } from './baseInput';
import type { CineBuffer } from './cineBuffer';
import type { SimInput, SimOutput } from './protocol';
import { SimulatorCore } from './simulatorCore';
import type { StripEngine } from './stripEngine';

const caseDef = loadCaseById('normal-excellent-window');

test('resident colour acquires distinct frames at the transmit rate; falling back restores the serial budget', () => {
  const base = baseInput({ modality: 'color', rendererBackend: 'webgl2', quality: 'high' });
  const live = {
    ...base,
    settings: { ...base.settings, depthCm: 18, sectorDeg: 84 },
    color: { ...base.color, parallelReceive: false, boxThetaMinRad: -0.29, boxThetaMaxRad: 0.29, boxRMaxCm: 15.8 },
  };
  const core = new SimulatorCore(caseDef, live, { createGpu: simulatedGpuFactory().create });
  try {
    const times: number[] = [];
    let rate = 0;
    for (let tick = 0; tick < 160; tick++) {
      const out = core.step(1 / 60);
      if (!out) continue;
      const stamp = out.acquisition?.colorTimeS;
      if (tick >= 30 && stamp != null && stamp !== times.at(-1)) {
        assert.equal(out.stats.dopplerPipe, 'gpu-deferred');
        assert.equal(out.cadenceHz, out.simulatedFps);
        times.push(stamp);
        rate = out.simulatedFps;
      }
      core.recycle(out.rgba);
    }
    assert.ok(times.length > 20);
    const duration = times.at(-1)! - times[0]!;
    assert.ok(Math.abs(times.length - 1 - duration * rate) < 0.5);
    core.setInput({ ...live, rendererBackend: 'procedural' });
    let cpu = core.step(0.1);
    if (!cpu) cpu = core.step(0.1);
    assert.ok(cpu);
    assert.equal(cpu.stats.dopplerPipe, 'cpu');
    assert.ok(cpu.cadenceHz < 0.75 * rate);
    core.recycle(cpu.rgba);
  } finally {
    core.dispose();
  }
});

test('a live 2D probe movement forms the latest requested plane at the next drawable tick', () => {
  const live = baseInput();
  const core = new SimulatorCore(caseDef, live);
  try {
    const initial = core.step(0)!;
    core.recycle(initial.rgba);
    core.setInput({ ...live, probe: { ...live.probe } });
    assert.equal(core.step(0.0002), null, 'unchanged control follows the normal clock');
    core.setInput({ ...live, probe: { ...live.probe, tiltDeg: live.probe.tiltDeg + 4 } });
    core.setInput({ ...live, probe: { ...live.probe, tiltDeg: live.probe.tiltDeg - 4 } });
    assert.equal(core.step(0.0002, false), null, 'two in-flight frames still apply backpressure');
    const changed = core.step(0.0002);
    assert.ok(changed, 'the next drawable tick presents the new plane');
    assert.equal(changed.acquisition?.probe.tiltDeg, live.probe.tiltDeg - 4);
    assert.ok(changed.timeS - initial.timeS < 0.001, 'moving the probe does not advance the cardiac clock');
    core.recycle(changed.rgba);
    assert.equal(core.step(0.0002), null, 'one movement produces one immediate frame');
  } finally { core.dispose(); }
});

function internals(core: SimulatorCore): { cine: CineBuffer; strips: StripEngine } {
  return core as unknown as { cine: CineBuffer; strips: StripEngine };
}

function stepLive(core: SimulatorCore, ticks: number): void {
  for (let i = 0; i < ticks; i++) {
    const out = core.step(1 / 30);
    if (out) core.recycle(out.rgba);
  }
}

test('B-mode keeps persistence for short tilts and sheds the previous plane at a window change', () => {
  const live = baseInput({ modality: '2d', rendererBackend: 'procedural', quality: 'low' });
  const core = new SimulatorCore(caseDef, { ...live, settings: { ...live.settings, persistence: 0.6 } });
  try {
    const apical = core.request({ kind: 'canonicalControl', viewId: 'a4c' });
    const longAxis = core.request({ kind: 'canonicalControl', viewId: 'plax' });
    assert.ok(apical?.kind === 'canonicalControl' && longAxis?.kind === 'canonicalControl');
    const settings = { ...live.settings, persistence: 0.6 };
    core.setInput({ ...live, settings, probe: apical.control });
    stepLive(core, 5);
    core.setInput({ ...live, settings, probe: nudgedControl(apical.control, 4, 0) });
    stepLive(core, 1);
    const tilted = internals(core).cine.newest!;
    assert.ok(tilted.formation.persistence > 0);
    core.setInput({ ...live, settings, probe: longAxis.control });
    stepLive(core, 1);
    const jumped = internals(core).cine.newest!;
    assert.ok(jumped.frameId > tilted.frameId);
    assert.equal(jumped.formation.persistence, 0);
    stepLive(core, 3);
    assert.ok(internals(core).cine.newest!.formation.persistence > 0);
  } finally {
    core.dispose();
  }
});

test('B-mode persistence weighs the history per acquired frame, not per formed frame', () => {
  // medium CPU tier: 68.6 Hz acquired, 36.9 Hz formed, so each formed frame keeps 0.35^1.86 = 0.142 of the previous one
  const live = baseInput({ quality: 'medium' });
  const core = new SimulatorCore(caseDef, live);
  try {
    stepLive(core, 4);
    let formation = internals(core).cine.newest!.formation;
    for (let i = 0; i < 4; i++) {
      const out = core.step(1 / formation.cadenceHz);
      if (out) core.recycle(out.rgba);
      formation = internals(core).cine.newest!.formation;
    }
    assert.ok(formation.cadenceHz < 0.7 * formation.acquisitionFps);
    const expected = Math.pow(
      live.settings.persistence,
      formation.acquisitionFps / formation.cadenceHz,
    );
    assert.ok(Math.abs(formation.persistence - expected) < 1e-3, `${formation.persistence} vs ${expected}`);
  } finally {
    core.dispose();
  }
});

test('frozen, an unchanged image is not composed again; a cine scroll or a resize answers at the next tick', () => {
  const live = baseInput();
  const core = new SimulatorCore(caseDef, live);
  stepLive(core, 8);
  const newest = internals(core).cine.newest!.frameId;
  const frozen = { ...live, frozen: true };
  core.setInput(frozen);
  const first = core.step(0.08);
  assert.ok(first?.frozen);
  assert.equal(first.frameId, newest);
  core.recycle(first.rgba);
  // the learner measures on it while the worker ticks every 80 ms: 12.5 whole frames a second were composed and sent
  for (let i = 0; i < 25; i++) assert.equal(core.step(0.08), null, `tick ${i}: nothing changed`);

  core.setInput({ ...frozen, cineOffset: -3 });
  const scrolled = core.step(0.08);
  assert.ok(scrolled?.frozen);
  assert.equal(scrolled.frameId, newest - 3);
  assert.equal(scrolled.cineOffset, -3);
  core.recycle(scrolled.rgba);
  assert.equal(core.step(0.08), null);

  core.setInput({ ...frozen, cineOffset: -3, display: { width: 400, height: 300 } });
  const resized = core.step(0.08);
  assert.equal(resized?.frameId, newest - 3);
  assert.equal(resized.width, 400);
  core.recycle(resized.rgba);
  assert.equal(core.step(0.08), null);

  // live again, then frozen: the newest frame is sent again
  core.setInput(live);
  stepLive(core, 3);
  core.setInput(frozen);
  assert.equal(core.step(0.08)?.frameId, internals(core).cine.newest!.frameId);
  core.dispose();
});

test('frozen 2D, gain and dynamic range re-display the stored frame and leave its acquired bytes alone', () => {
  const live = baseInput();
  const core = new SimulatorCore(caseDef, live);
  try {
    stepLive(core, 8);
    const frozen = { ...live, frozen: true };
    const meanRed = (out: SimOutput) => {
      const rgba = new Uint8ClampedArray(out.rgba);
      let sum = 0;
      for (let i = 0; i < rgba.length; i += 4) sum += rgba[i]!;
      return sum / (rgba.length / 4);
    };
    core.setInput(frozen);
    const acquired = core.step(0.08)!;
    const acquiredRgba = new Uint8ClampedArray(acquired.rgba.slice(0));
    const stored = new Uint8ClampedArray(internals(core).cine.newest!.display);
    const settingsAt = (patch: Partial<SimInput['settings']>) => ({
      ...frozen,
      settings: { ...live.settings, ...patch },
    });
    core.setInput(settingsAt({ gainDb: live.settings.gainDb + 12 }));
    const brighter = core.step(0.08)!;
    assert.ok(meanRed(brighter) > meanRed(acquired) + 8, `${meanRed(brighter)} vs ${meanRed(acquired)}`);
    core.setInput(settingsAt({ dynamicRangeDb: 45 }));
    const narrower = core.step(0.08)!;
    assert.notDeepEqual(new Uint8ClampedArray(narrower.rgba), acquiredRgba);
    assert.deepEqual(internals(core).cine.newest!.display, stored, 'the cine keeps the acquired bytes');
    core.setInput(settingsAt({}));
    const back = core.step(0.08)!;
    assert.deepEqual(new Uint8ClampedArray(back.rgba), acquiredRgba);
    for (const out of [acquired, brighter, narrower, back]) core.recycle(out.rgba);
  } finally {
    core.dispose();
  }
});

test('frozen colour, the live Invert swaps red and blue as on a scanner in cine review', () => {
  const mr = loadCaseById('mvp-primary-mr');
  const { heart, thorax } = buildCaseModels(mr, REST_PATIENT);
  const base = baseInput();
  const box = colorBoxForView('a4c', base.settings.depthCm, (base.settings.sectorDeg * Math.PI) / 180);
  const live: SimInput = {
    ...base,
    probe: canonicalControl(getViewTarget('a4c'), heart, thorax),
    modality: 'color',
    quality: 'low',
    rendererBackend: 'procedural',
    display: { width: 480, height: 380 },
    color: { ...DEFAULT_COLOR, ...box },
  };
  const core = new SimulatorCore(mr, live);
  try {
    stepLive(core, 40);
    const counts = (out: SimOutput) => {
      const rgba = new Uint8ClampedArray(out.rgba);
      let red = 0;
      let blue = 0;
      for (let p = 0; p < rgba.length; p += 4) {
        const r = rgba[p]!, g = rgba[p + 1]!, b = rgba[p + 2]!;
        if (r - Math.max(g, b) > 40) red++;
        else if (b - Math.max(r, g) > 40) blue++;
      }
      return { red, blue };
    };
    const frozen = { ...live, frozen: true, cineOffset: 0 };
    core.setInput(frozen);
    const acquired = counts(core.step(0.08)!);
    core.setInput({ ...frozen, color: { ...frozen.color, invert: true } });
    const inverted = counts(core.step(0.08)!);
    // measured 753/224 red/blue acquired, 237/716 inverted (it stayed 753/224 when invert was locked to the acquisition)
    assert.ok(acquired.red > 2 * acquired.blue, JSON.stringify(acquired));
    assert.ok(inverted.blue > 2 * inverted.red, JSON.stringify(inverted));
    assert.ok(Math.abs(inverted.blue - acquired.red) < 0.1 * acquired.red, `${JSON.stringify(acquired)} → ${JSON.stringify(inverted)}`);
    core.setInput(frozen);
    assert.deepEqual(counts(core.step(0.08)!), acquired, 'invert off again gives the acquired colours back');
  } finally {
    core.dispose();
  }
});

test('a frozen M-mode trace and the sector above any strip follow the grey settings, as acquired live at them', () => {
  const live = baseInput({ modality: 'm-mode' });
  const ticks = 40;
  const settingsAt = (patch: Partial<SimInput['settings']>) => ({ ...live.settings, ...patch });
  const means = (out: SimOutput) => {
    const rgba = new Uint8ClampedArray(out.rgba);
    let sector = 0;
    let strip = 0;
    for (let y = 0; y < out.height; y++)
      for (let x = 0; x < out.width; x++) {
        const v = rgba[(y * out.width + x) * 4]!;
        if (y < out.strip.y - 2) sector += v;
        else if (y >= out.strip.y && y < out.strip.y + out.strip.height) strip += v;
      }
    return { sector: sector / ((out.strip.y - 2) * out.width), strip: strip / (out.strip.height * out.width) };
  };
  const core = new SimulatorCore(caseDef, live);
  try {
    stepLive(core, ticks);
    const frozen = { ...live, frozen: true };
    core.setInput(frozen);
    const acquired = core.step(0.08)!;
    assert.equal(acquired.strip.kind, 'm-mode');
    const acquiredRgba = new Uint8ClampedArray(acquired.rgba.slice(0));
    const acquiredMeans = means(acquired);
    const stored = new Uint8ClampedArray(core.mmodeStrip!.grey);
    for (const patch of [
      { gainDb: live.settings.gainDb + 12 },
      { dynamicRangeDb: 50 },
      { tgcDb: [0, 0, 6, 10, 10, 4, 0, -6] },
    ]) {
      core.setInput({ ...frozen, settings: settingsAt(patch) });
      const out = core.step(0.08)!;
      const shown = means(out);
      // the same strip acquired live at that setting
      const ref = new SimulatorCore(caseDef, { ...live, settings: settingsAt(patch) });
      stepLive(ref, ticks);
      ref.setInput({ ...live, settings: settingsAt(patch), frozen: true });
      const want = means(ref.step(0.08)!);
      ref.dispose();
      const label = JSON.stringify(patch);
      assert.ok(Math.abs(shown.strip - want.strip) < 1.5, `${label} strip ${shown.strip} vs ${want.strip}`);
      assert.ok(Math.abs(shown.sector - want.sector) < 1.5, `${label} sector ${shown.sector} vs ${want.sector}`);
      assert.notDeepEqual(new Uint8ClampedArray(out.rgba), acquiredRgba, `${label} re-displayed`);
      if ('gainDb' in patch) assert.ok(shown.strip > acquiredMeans.strip + 8, `${shown.strip} vs ${acquiredMeans.strip}`);
    }
    assert.deepEqual(core.mmodeStrip!.grey, stored, 'the strip keeps the acquired bytes');
    core.setInput({ ...frozen, settings: settingsAt({}) });
    assert.deepEqual(new Uint8ClampedArray(core.step(0.08)!.rgba), acquiredRgba);
  } finally {
    core.dispose();
  }

  // the sector above a spectral strip, converted once per frame, is converted again at a new 2D gain
  const pw = baseInput({ modality: 'pw' });
  const pwCore = new SimulatorCore(caseDef, pw);
  try {
    stepLive(pwCore, 12);
    pwCore.setInput({ ...pw, frozen: true });
    const before = means(pwCore.step(0.08)!);
    pwCore.setInput({ ...pw, frozen: true, settings: { ...pw.settings, gainDb: pw.settings.gainDb + 12 } });
    const after = means(pwCore.step(0.08)!);
    assert.ok(after.sector > before.sector + 3, `${after.sector} vs ${before.sector}`);
    assert.equal(after.strip, before.strip, 'the spectral strip follows its own gain');
  } finally {
    pwCore.dispose();
  }
});

test('frozen over a strip, the frame is formed again when the strip history it overlays is reset', () => {
  const live = baseInput({ modality: 'pw' });
  const core = new SimulatorCore(caseDef, live);
  stepLive(core, 12);
  core.setInput({ ...live, frozen: true });
  const first = core.step(0.08);
  assert.equal(first?.strip.kind, 'spectral');
  core.recycle(first.rgba);
  assert.equal(core.step(0.08), null);
  // the strip history under the frozen frame is reset (frozen, only a new session does so; other restarts wait for the
  // live image, `restartStrips`): the screen follows the core, and neither shows nor traces a strip it no longer holds
  internals(core).strips.reset();
  const after = core.step(0.08);
  assert.ok(after?.frozen, 'formed again');
  assert.equal(after.frameId, first.frameId, 'the same frame');
  assert.equal(after.strip.kind, null, 'without the strip it overlaid');
  assert.equal(after.strip.columns, 0);
  assert.equal(core.request({ kind: 'autoTrace', x0: 10, x1: 300 }), null, 'nor traced');
  core.dispose();
});

/**
 * A PW strip acquired live while the experimental image loads, then frozen (the frozen frame shown, its strip area and
 * auto-trace kept), and the image's module arriving frozen: its loader callback runs then, as in the worker.
 */
async function frozenWhenAnAssetArrives() {
  // the module starts loading on the first frame; until it arrives the lattice forms the image
  const live = baseInput({ modality: 'pw', imageFormation: 'cole' });
  const core = new SimulatorCore(caseDef, live);
  stepLive(core, 45);
  const frozen = { ...live, frozen: true };
  core.setInput(frozen);
  const first = core.step(0.08);
  assert.equal(first?.strip.kind, 'spectral');
  const stripBytes = (o: SimOutput): Uint8ClampedArray =>
    new Uint8ClampedArray(o.rgba, o.strip.y * o.width * 4).slice();
  const firstStrip = stripBytes(first);
  assert.ok(firstStrip.some((v, i) => i % 4 !== 3 && v > 0), 'a strip on screen');
  const firstTrace = core.request({ kind: 'autoTrace', x0: 10, x1: 300 });
  assert.ok(firstTrace, 'measured on');
  core.recycle(first.rgba);
  await core.coleReady();
  return { core, live, frozen, first, firstStrip, firstTrace, stripBytes };
}

test('frozen over a strip, an experimental asset arriving leaves the strip as it is, auto-trace included', async () => {
  const { core, frozen, first, firstStrip, firstTrace, stripBytes } = await frozenWhenAnAssetArrives();
  // before, the asset reset the strips under the frozen frame: it was shown again without them (0 columns), and the
  // auto-trace answered nothing until the image was live again
  assert.equal(core.step(0.08), null, 'the frozen frame stands: nothing it shows changed');
  assert.deepEqual(core.request({ kind: 'autoTrace', x0: 10, x1: 300 }), firstTrace);
  core.setInput({ ...frozen, cineOffset: -1 });
  core.recycle(core.step(0.08)!.rgba);
  core.setInput(frozen);
  const back = core.step(0.08);
  assert.equal(back?.frameId, first.frameId);
  assert.equal(back.strip.kind, 'spectral');
  assert.equal(back.strip.acquisitionId, first.strip.acquisitionId, 'the same acquisition');
  assert.deepEqual(stripBytes(back), firstStrip, 'drawn as it was');
  core.recycle(back.rgba);
  // nor does another heart, chosen in dev mode while frozen: the strip of the frozen frame is the one measured on
  core.setInput({ ...frozen, anatomy: 'rodero' });
  const otherHeart = core.step(0.08);
  assert.equal(otherHeart?.strip.acquisitionId, first.strip.acquisitionId);
  assert.deepEqual(core.request({ kind: 'autoTrace', x0: 10, x1: 300 }), firstTrace);
  core.dispose();
});

test('frozen over a frame formed while the convolution loaded, the Dev panel says so after it arrives', async () => {
  const { core, live, frozen, first } = await frozenWhenAnAssetArrives();
  assert.equal(first.stats['imagen'], 'convolución (cargando…)', 'formed by the lattice: the module still loading');
  // composed again (a scroll and back): before, it took the loader's state and said the frame was formed by the module
  core.setInput({ ...frozen, cineOffset: -1 });
  core.recycle(core.step(0.08)!.rgba);
  core.setInput(frozen);
  const back = core.step(0.08);
  assert.equal(back?.frameId, first.frameId);
  assert.equal(back.stats['imagen'], 'convolución (cargando…)', 'the frame as it was formed');
  core.recycle(back.rgba);
  core.setInput(live);
  assert.equal(core.step(1 / 30)?.stats['imagen'], 'convolución', 'live, formed by it');
  core.dispose();
});

test('the strips start a new acquisition at the first live step after the unfreeze', async () => {
  const { core, live, first } = await frozenWhenAnAssetArrives();
  const head = core.spectralStrip.head;
  core.setInput(live);
  const out = core.step(1 / 30);
  assert.ok(out && !out.frozen);
  assert.equal(out.strip.kind, 'spectral');
  assert.notEqual(out.strip.acquisitionId, first.strip.acquisitionId, 'acquired again with the asset');
  assert.ok(core.spectralStrip.head < head, `the sweep starts again: head ${core.spectralStrip.head} < ${head}`);
  core.dispose();
});

test('with no room to present, the core acquires on without composing, and a frozen change waits for room', () => {
  const live = baseInput({ modality: 'pw' });
  const core = new SimulatorCore(caseDef, live);
  stepLive(core, 6);
  const { cine } = internals(core);
  const before = cine.newest!.frameId;
  const head = core.spectralStrip.head;
  // the worker composed these frames, bitmap and all, and then dropped them
  for (let i = 0; i < 10; i++) assert.equal(core.step(1 / 30, false), null, `tick ${i}`);
  assert.ok(cine.newest!.frameId > before, 'the 2D went on being acquired');
  assert.notEqual(core.spectralStrip.head, head, 'and the sweep went on');
  assert.equal(core.droppedFrames, 10);
  const next = core.step(1 / 30);
  assert.ok(next);
  assert.equal(next.frameId, cine.newest!.frameId, 'the next frame with room is the newest');
  core.recycle(next.rgba);

  core.setInput({ ...live, frozen: true });
  assert.equal(core.step(0.08, false), null);
  const shown = core.step(0.08);
  assert.ok(shown?.frozen, 'the frozen frame that found no room is sent at the next tick');
  assert.equal(core.droppedFrames, 10, 'waiting to send a frozen frame is not dropping one');
  core.dispose();
});

test('the sector above a strip is the scan conversion of the frame it shows, on every tick', () => {
  // the sector is converted once per 2D frame and copied on the ticks that only move the sweep; a new frame, tint map or
  // size converts it again
  const live = baseInput({ modality: 'pw', display: { width: 480, height: 400 } });
  const core = new SimulatorCore(caseDef, live);
  const { cine } = internals(core);
  let sweepOnly = 0;
  let lastFrameId = -1;
  const check = (inp: SimInput, ticks: number): void => {
    for (let i = 0; i < ticks; i++) {
      const out = core.step(1 / 30);
      assert.ok(out);
      const cf = cine.newest!;
      assert.equal(out.frameId, cf.frameId);
      if (cf.frameId === lastFrameId) sweepOnly++;
      lastFrameId = cf.frameId;
      const m = computeSectorMapping(
        cf.spec,
        out.width,
        out.sector.height,
        inp.settings.invertLR,
        inp.settings.zoom,
      );
      const expected = new Uint8ClampedArray(out.width * out.sector.height * 4);
      scanConvertLut(cf.display, buildScanLut(cf.spec, m), expected, inp.settings.tintMap);
      const got = new Uint8ClampedArray(out.rgba, 0, expected.length);
      let differing = 0;
      for (let k = 0; k < expected.length; k++) if (got[k] !== expected[k]) differing++;
      assert.equal(differing, 0, `frame ${cf.frameId}, ${out.width}×${out.height}: sector bytes differ`);
      core.recycle(out.rgba);
    }
  };
  check(live, 30);
  const tinted = { ...live, settings: { ...live.settings, tintMap: 'sepia' as const } };
  core.setInput(tinted);
  check(tinted, 10);
  const resized = { ...tinted, display: { width: 560, height: 420 } };
  core.setInput(resized);
  check(resized, 10);
  assert.ok(sweepOnly >= 10, `${sweepOnly} of 50 ticks moved only the sweep`);
  core.dispose();
});

test('frozen HUD frame rate, cadence and color rate stay locked to the displayed cine frame instead of live settings', () => {
  const stepUntilFrame = (core: SimulatorCore): SimOutput => {
    for (let i = 0; i < 10; i++) {
      const out = core.step(1 / 30);
      if (out) return out;
    }
    throw new Error('expected a live frame within 10 ticks');
  };
  const base = baseInput();
  const deep2d: SimInput = {
    ...base,
    modality: '2d',
    settings: { ...base.settings, depthCm: 18, sectorDeg: 90, lineDensity: 'high', harmonics: true },
  };
  const core = new SimulatorCore(caseDef, deep2d);
  stepLive(core, 6);
  const deepOut = stepUntilFrame(core);
  const deepFps = deepOut.simulatedFps;
  const deepCadence = deepOut.cadenceHz;
  const deepCount = internals(core).cine.length;
  core.recycle(deepOut.rgba);

  const shallowColor: SimInput = {
    ...deep2d,
    modality: 'color',
    settings: { ...deep2d.settings, depthCm: 12, sectorDeg: 70, lineDensity: 'medium', harmonics: false },
  };
  core.setInput(shallowColor);
  stepLive(core, 8);
  const colorOut = stepUntilFrame(core);
  const colorFps = colorOut.simulatedFps;
  const colorCadence = colorOut.cadenceHz;
  const colorRate = colorOut.colorFps;
  assert.ok(Math.abs(colorFps - deepFps) > 5, `expected distinct FR (${deepFps} vs ${colorFps})`);
  assert.ok(colorRate > 0);
  core.recycle(colorOut.rgba);

  // Freeze on the shallow Color frame, then drastically change live console settings while frozen.
  const frozenEdited: SimInput = {
    ...shallowColor,
    frozen: true,
    modality: '2d',
    settings: { ...shallowColor.settings, depthCm: 22, sectorDeg: 45, lineDensity: 'low', harmonics: true },
  };
  core.setInput(frozenEdited);
  const frozenNow = core.step(0.08);
  assert.ok(frozenNow?.frozen);
  assert.equal(frozenNow.simulatedFps, colorFps, 'frozen FR must not follow live depth/sector/modality edits');
  assert.equal(frozenNow.cadenceHz, colorCadence, 'frozen cadence must not follow live edits');
  assert.equal(frozenNow.colorFps, colorRate, 'frozen colorFps must stay at the frame’s acquired color rate');
  assert.equal(frozenNow.acquisition?.settings.depthCm, 12);
  core.recycle(frozenNow.rgba);

  // Scrub back into the earlier deep 2D frames: FR, cadence and colorFps should match that cine frame.
  const totalFrames = internals(core).cine.length;
  const backOffset = -(totalFrames - deepCount + 1);
  core.setInput({ ...frozenEdited, cineOffset: backOffset });
  const frozenEarlier = core.step(0.08);
  assert.ok(frozenEarlier?.frozen);
  assert.equal(frozenEarlier.acquisition?.settings.depthCm, 18);
  assert.equal(frozenEarlier.simulatedFps, deepFps, 'scrubbed cine frame must report its own acquired FR');
  assert.equal(frozenEarlier.cadenceHz, deepCadence);
  assert.equal(frozenEarlier.colorFps, 0);
  core.recycle(frozenEarlier.rgba);
  core.dispose();
});

test('B-mode invalidates persistence history on pre-grayMap setting changes and preserves it on post-persistence changes (CPU & GPU)', () => {
  const runChecks = (backend: SimInput['rendererBackend'], createGpu?: ReturnType<typeof simulatedGpuFactory>['create']) => {
    const live = baseInput({ modality: '2d', rendererBackend: backend, quality: 'low' });
    let settings = { ...live.settings, persistence: 0.7, gainDb: 12 };
    const core = new SimulatorCore(caseDef, { ...live, settings }, createGpu ? { createGpu } : undefined);
    try {
      stepLive(core, 5);
      assert.ok(internals(core).cine.newest!.formation.persistence > 0, `${backend}: settled persistence > 0`);

      // Pre-grayMap edits reset persistence to 0 on frame 0 so stale log-buffer brightness/filters never bleed through,
      // then resume temporal persistence on frame 1.
      const preGrayMapEdits: Array<[string, Partial<SimInput['settings']>]> = [
        ['gainDb', { gainDb: -12 }],
        ['tgcDb', { tgcDb: [4, 2, 0, 0, 0, 0, -2, -4] }],
        ['dynamicRangeDb', { dynamicRangeDb: 45 }],
        ['powerDb', { powerDb: -6 }],
        ['frequencyMHz', { frequencyMHz: 1.75 }],
        ['harmonics', { harmonics: false }],
        ['sri', { sri: 0.8 }],
        ['edgeEnhance', { edgeEnhance: 0.5 }],
      ];
      for (const [label, patch] of preGrayMapEdits) {
        settings = { ...settings, ...patch };
        core.setInput({ ...live, settings });
        stepLive(core, 1);
        assert.equal(
          internals(core).cine.newest!.formation.persistence,
          0,
          `${backend}: ${label} change must reset persistence on frame 0`,
        );
        stepLive(core, 1);
        assert.ok(
          internals(core).cine.newest!.formation.persistence > 0,
          `${backend}: ${label} persistence must resume on frame 1`,
        );
      }

      // Post-persistence / presentation edits keep persistence history intact on frame 0.
      for (const [label, patch] of [
        ['grayMap', { grayMap: 'vivid' as const }],
        ['tintMap', { tintMap: 'sepia' as const }],
        ['invertLR', { invertLR: true }],
        ['persistence', { persistence: 0.5 }],
      ] as const) {
        settings = { ...settings, ...patch };
        core.setInput({ ...live, settings });
        stepLive(core, 1);
        assert.ok(
          internals(core).cine.newest!.formation.persistence > 0,
          `${backend}: ${label} must preserve persistence history`,
        );
      }
    } finally {
      core.dispose();
    }
  };

  runChecks('procedural');
  runChecks('webgl2', simulatedGpuFactory().create);

  // Verify zero stale ghosting in actual frame-0 pixels after a large gain drop with high persistence.
  const base = baseInput({ modality: '2d', rendererBackend: 'procedural', quality: 'low' });
  const meanDisplay = (arr: Uint8ClampedArray) => {
    let s = 0;
    for (let i = 0; i < arr.length; i++) s += arr[i]!;
    return s / arr.length;
  };
  const hot = new SimulatorCore(caseDef, { ...base, settings: { ...base.settings, persistence: 0.85, gainDb: 18 } });
  const cold = new SimulatorCore(caseDef, { ...base, settings: { ...base.settings, persistence: 0.85, gainDb: -18 } });
  try {
    stepLive(hot, 6);
    stepLive(cold, 6);
    const hotBefore = meanDisplay(internals(hot).cine.newest!.display);
    hot.setInput({ ...base, settings: { ...base.settings, persistence: 0.85, gainDb: -18 } });
    stepLive(hot, 1);
    stepLive(cold, 1);
    const hotAfter = meanDisplay(internals(hot).cine.newest!.display);
    const coldNow = meanDisplay(internals(cold).cine.newest!.display);
    assert.ok(hotBefore > coldNow + 30, `fixture bright (${hotBefore}) vs dark (${coldNow})`);
    assert.ok(
      Math.abs(hotAfter - coldNow) < 2,
      `frame 0 after +18→−18 dB drop must match cold dark frame without ghosting (${hotAfter} vs ${coldNow})`,
    );
  } finally {
    hot.dispose();
    cold.dispose();
  }
});
