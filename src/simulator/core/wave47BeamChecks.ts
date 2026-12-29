import assert from 'node:assert/strict';
import { useSimStore } from '@/app/store';
import { buildInput } from '@/app/useSimulation';
import { loadCaseById } from '@/cases';
import { acquisitionFrameRate, colorReceiveLines } from '@/simulator/renderer/frameRate';
import { polarToPixel } from '@/simulator/renderer/scanConvert';
import { beamMarks } from '@/ui/cutMap';
import { drawOverlay } from '@/ui/display/overlayDraw';
import { acquisitionOutput, transmitComponents } from './acousticOutputModes';
import { constrainAcquisition } from './acquisitionInput';
import type { SimOutput } from './protocol';
import { SimulatorCore } from './simulatorCore';

/** Capture paths from the production overlay without a browser or rasterization. */
function overlayPaths(hud: SimOutput) {
  type Point = { x: number; y: number };
  const paths: Point[][] = [];
  let path: Point[] = [];
  const ctx = new Proxy({
    beginPath() { path = []; },
    moveTo(x: number, y: number) { path.push({ x, y }); },
    lineTo(x: number, y: number) { path.push({ x, y }); },
    stroke() { paths.push(path); },
    measureText(text: string) { return { width: text.length * 7 }; },
    createLinearGradient() { return { addColorStop() {} }; },
    createRadialGradient() { return { addColorStop() {} }; },
  }, { get: (target, key) => Reflect.get(target, key) ?? (() => {}) });
  const canvas = { width: hud.width, height: hud.height, getContext: () => ctx } as unknown as HTMLCanvasElement;
  const env = globalThis as { window?: unknown };
  const previous = env.window;
  env.window = { devicePixelRatio: 1 };
  try {
    drawOverlay(canvas, hud, useSimStore.getState(), []);
  } finally {
    if (previous === undefined) delete env.window;
    else env.window = previous;
  }
  return paths;
}

export function runBeamChecks(): void {
  const get = useSimStore.getState;
  const initial = get();
  const caseId = 'normal-excellent-window';
  const input = () => buildInput({ width: 480, height: 600 });
  const theta = 39 * Math.PI / 180;
  const edge = 20 * Math.PI / 180;
  useSimStore.setState({ caseId, mode: 'sandbox', quality: 'low', rendererBackend: 'procedural', frozen: false });
  get().setModality('pw');
  get().setSettings({ sectorDeg: 100, depthCm: 16 });
  get().setCursor(theta, 14);
  get().setColor({ boxThetaMinRad: -0.8, boxThetaMaxRad: 0.8, boxRMinCm: 2, boxRMaxCm: 15 });
  const wide = input();
  const core = new SimulatorCore(loadCaseById(caseId), wide);
  try {
    const before = core.step(0.1)!;
    assert.equal(before.gate?.thetaRad, theta);
    get().setSettings({ sectorDeg: 40 });
    assert.equal(get().cursorThetaRad, edge);
    assert.equal(get().cursorByMode.pw?.cursorThetaRad, edge);
    core.setInput(input());
    const narrow = core.step(0.01)!;
    assert.equal(narrow.gate?.thetaRad, edge);
    assert.notEqual(narrow.strip.acquisitionId, before.strip.acquisitionId);
    assert.ok(narrow.strip.headColumn < before.strip.headColumn, 'the old sweep must not cross the sector edge');
    get().setSettings({ depthCm: 10 });
    assert.equal(get().gateDepthCm, 10);
    const raw = { ...wide, settings: get().settings };
    const effective = constrainAcquisition(raw);
    assert.deepEqual(effective.color, get().color);
    assert.equal(effective.cursorThetaRad, edge);
    assert.equal(effective.gateDepthCm, 10);
    assert.equal(effective.color.boxThetaMinRad, -edge);
    assert.equal(effective.color.boxThetaMaxRad, edge);
    assert.equal(effective.color.boxRMaxCm, 10);
    assert.deepEqual(constrainAcquisition(effective), effective);
    // Send the original, now invalid coordinates to the worker boundary as well.
    core.setInput(raw);
    const hud = core.step(0.01)!;
    assert.notEqual(hud.strip.acquisitionId, narrow.strip.acquisitionId);
    assert.equal(hud.acquisition?.cursorThetaRad, edge);
    assert.equal(hud.acquisition?.gateDepthCm, 10);
    assert.equal(hud.gate?.thetaRad, edge);
    assert.equal(hud.gate.depthCm, 10);
    assert.equal(hud.strip.gateDepthCm, 10);
    const p0 = polarToPixel(hud.sector, 0.3, edge);
    const p1 = polarToPixel(hud.sector, hud.gate.depthCm, hud.gate.thetaRad);
    const legacy = { ...hud, acquisition: { ...hud.acquisition!, cursorThetaRad: theta, gateDepthCm: 14 } };
    const marks = beamMarks(hud.sector, legacy.acquisition);
    assert.deepEqual(marks.line, { x0: p0.x, y0: p0.y, x1: p1.x, y1: p1.y, kind: 'spectral' });
    const paths = overlayPaths(legacy);
    assert.ok(paths.some(p => p.length === 2 && p[0]!.x === p0.x && p[0]!.y === p0.y &&
      p[1]!.x === p1.x && p[1]!.y === p1.y));
    assert.equal(marks.gate.length, 2);
    const centerX = marks.gate.reduce((sum, b) => sum + b.x0 + b.x1, 0) / 4;
    const centerY = marks.gate.reduce((sum, b) => sum + b.y0 + b.y1, 0) / 4;
    const divergenceCm = Math.hypot(centerX - p1.x, centerY - p1.y) / hud.sector.pxPerCm;
    assert.ok(divergenceCm < 1e-12, 'sample to map divergence ' + divergenceCm + ' cm');
    for (const bar of marks.gate) {
      const x = (bar.x0 + bar.x1) / 2, y = (bar.y0 + bar.y1) / 2;
      assert.ok(paths.some(p => p.length === 2 && Math.hypot(
        (p[0]!.x + p[1]!.x) / 2 - x, (p[0]!.y + p[1]!.y) / 2 - y,
      ) < 1e-9), 'gate centers agree on both displays');
    }

    const color = { ...raw, modality: 'color' as const };
    const clipped = constrainAcquisition(color);
    const fps = acquisitionFrameRate(clipped.settings, clipped.color);
    assert.equal(colorReceiveLines(clipped.color), 40);
    assert.equal(acquisitionFrameRate(color.settings, color.color), fps);
    assert.deepEqual(acquisitionOutput(color), acquisitionOutput(clipped));
    const tx = transmitComponents(color).find(t => t.component.kind === 'color')!.component;
    assert.equal(tx.scanRad, 2 * edge);
    assert.equal(tx.focusCm, 6);
    core.setInput(color);
    const field = core.step(0.1)!;
    assert.equal(field.simulatedFps, fps);
    assert.deepEqual(field.acquisition?.color, clipped.color);
    const oldBox = { ...field.acquisition!, color: color.color };
    const box = beamMarks(field.sector, oldBox).box!;
    assert.deepEqual(box, beamMarks(field.sector, field.acquisition).box);
    const outline = overlayPaths({ ...field, acquisition: oldBox }).find(p => p.length === box.length - 1);
    assert.deepEqual(outline, box.slice(0, -1));

    get().setCursor(-theta, 0.1);
    assert.deepEqual(get().cursorByMode.pw, { cursorThetaRad: -edge, gateDepthCm: 0.5 });
    get().setColor({ boxThetaMinRad: 0.6, boxThetaMaxRad: 0.8, boxRMinCm: 13, boxRMaxCm: 14 });
    const displaced = get().color;
    assert.ok(-edge <= displaced.boxThetaMinRad && displaced.boxThetaMinRad < displaced.boxThetaMaxRad &&
      displaced.boxThetaMaxRad <= edge);
    assert.ok(0.5 <= displaced.boxRMinCm && displaced.boxRMinCm < displaced.boxRMaxCm && displaced.boxRMaxCm <= 10);
  } finally {
    core.dispose();
    useSimStore.setState(initial, true);
  }
}
