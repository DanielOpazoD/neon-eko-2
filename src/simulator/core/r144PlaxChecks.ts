import assert from 'node:assert/strict';
import { test } from 'node:test';
import { loadCaseById } from '@/cases';
import { evaluateTechnique } from '@/education/technique';
import { AORTIC_ROOT_WALL_CM } from '@/simulator/anatomy/aorticValve';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { Structure } from '@/simulator/anatomy/tissue';
import { detectPlaxFrameAxes, extractPlaxAorticRoot, extractPlaxLaAp } from '@/simulator/measurements/autoPlax';
import { inPhaseWindow } from '@/simulator/measurements/phaseWindow';
import { getMeasurementSpec } from '@/simulator/measurements/protocol';
import { pixelToPolar } from '@/simulator/renderer/scanConvert';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import { baseInput } from './baseInput';
import type { CineBuffer } from './cineBuffer';
import { SimulatorCore } from './simulatorCore';

test('49 · PLAX only for LVOT and LV dimensions, no ED during the A wave', () => {
  const context = { modality: '2d', viewScore: 95, phase: 0, phaseMarks: null, gate: null };
  const view = (id: string, viewId: string) =>
    evaluateTechnique(getMeasurementSpec(id)!, { ...context, viewId }).findings.find(f => f.code === 'view')?.level;
  for (const id of ['lv-edd', 'lv-esd', 'ivsd', 'lvpwd', 'lvot-diameter']) {
    assert.equal(view(id, 'plax'), 'ok', id);
    for (const other of ['psax-pm', 'a5c', 'a3c']) assert.equal(view(id, other), 'invalid', id);
  }
  const marks = {
    ejectionStart: 0.12, ejectionEnd: 0.45, mitralOpen: 0.54, eEnd: 0.80,
    hasAWave: true, aStart: 0.84, aEnd: 0.995,
  };
  const firstFrameAt20Hz = 0.05 / (60 / 70);
  for (const p of [0.94, 0.95, 0.96, 0.97, 0.98, 0.99, 0.081, marks.ejectionStart])
    assert.equal(inPhaseWindow('ed', p, marks), false);
  for (const p of [0.995, 0, 0.05, firstFrameAt20Hz, 0.08]) assert.equal(inPhaseWindow('ed', p, marks), true);
  assert.equal(inPhaseWindow('ed', 0.075, { ...marks, ejectionStart: 0.09 }), false);
  assert.equal(inPhaseWindow('ed', 0.05, { ...marks, ejectionStart: 0.05 }), false);
  const prolonged = { ...marks, eEnd: 1.47 };
  for (const p of [0, 0.214, 0.95]) assert.equal(inPhaseWindow('early-diastole', p, prolonged), false);
  assert.equal(inPhaseWindow('early-diastole', 0.65, prolonged), true);
});

test('49 · same-frame PLAX borders, gain-independent leading edges and pre-opening LA AP perpendicular to root', () => {
  const c = loadCaseById('normal-excellent-window');
  const { heart, thorax } = buildCaseModels(c, REST_PATIENT);
  const input = baseInput({ probe: canonicalControl(getViewTarget('plax'), heart, thorax) });
  input.settings.sectorDeg = 100;
  const core = new SimulatorCore(c, input);
  try {
    core.step(0);
    for (let i = 0; i < 17; i++) core.step(0.032);
    const result = core.request({ kind: 'autoPlax' });
    assert.ok(result?.kind === 'autoPlax' && result.result.ok);
    const calipers = new Map(result.result.calipers.map(m => [m.measurementId, m]));
    const lv = calipers.get('lv-edd')!;
    assert.deepEqual(lv.aPx, calipers.get('ivsd')!.bPx);
    assert.deepEqual(lv.bPx, calipers.get('lvpwd')!.aPx);
    const cine = (core as unknown as { cine: CineBuffer }).cine;
    const root = calipers.get('aortic-root')!;
    const expected = c.anatomy.aorta.sinusCm + AORTIC_ROOT_WALL_CM;
    assert.equal(getMeasurementSpec('aortic-root')!.truth(core.truth), expected);
    assert.ok(Math.abs(root.valueCm - expected) < 0.1);
    const ed = cine.select(root.offset)!;
    const native = extractPlaxAorticRoot(ed.structure, ed.spec, ed.display);
    const dimmed = Uint8ClampedArray.from(ed.display, v => 0.85 * v);
    assert.equal(native?.lengthCm, root.valueCm);
    assert.deepEqual(extractPlaxAorticRoot(ed.structure, ed.spec, dimmed), native);
    const la = calipers.get('la-ap')!;
    const frame = cine.select(la.offset)!;
    const opening = la.acquisition.phaseMarks.mitralOpen;
    assert.ok(la.phase <= opening && cine.select(la.offset + 1)!.phase > opening);
    assert.ok(la.phase > calipers.get('lv-esd')!.phase);
    const { uAo, uLv } = detectPlaxFrameAxes(frame.structure, frame.spec)!;
    const point = (p: typeof la.aPx) => {
      const { rCm, thetaRad } = pixelToPolar(la.sector, p.x, p.y);
      return { x: rCm * Math.sin(thetaRad), y: rCm * Math.cos(thetaRad) };
    };
    const a = point(la.aPx), b = point(la.bPx);
    const along = ({ ux, uy }: typeof uAo) => Math.abs((a.x - b.x) * ux + (a.y - b.y) * uy);
    assert.ok(along(uAo) < 1e-8 && along(uLv) > 0.2);
    const noRoot = frame.structure.map(id => id === Structure.AorticRoot ? Structure.None : id);
    assert.equal(extractPlaxLaAp(noRoot, frame.spec), null);
  } finally {
    core.dispose();
  }
});
