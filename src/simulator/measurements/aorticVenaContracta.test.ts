import assert from 'node:assert/strict';
import test from 'node:test';
import { loadCaseById } from '@/cases';
import { evaluateTechnique } from '@/education/technique';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { Structure } from '@/simulator/anatomy/tissue';
import { sampleTable } from '@/simulator/cardiac-cycle/cycleState';
import { baseInput } from '@/simulator/core/baseInput';
import type { CineBuffer } from '@/simulator/core/cineBuffer';
import { SimulatorCore } from '@/simulator/core/simulatorCore';
import { colorBoxForView } from '@/simulator/doppler/color/colorDoppler';
import { computeSectorMapping } from '@/simulator/renderer/scanConvert';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import { visibleAorticNeck } from './aorticVenaContracta';
import { venaContractaPlacement } from './mitralVenaContracta';
import { getMeasurementSpec } from './protocol';

test('PLAX colour shows the AR neck while the valve leaks, and grades a caliper across it', () => {
  const c = loadCaseById('aortic-regurgitation-severe');
  const { heart, thorax } = buildCaseModels(c, REST_PATIENT);
  const base = baseInput();
  const box = colorBoxForView('plax', base.settings.depthCm, (base.settings.sectorDeg * Math.PI) / 180);
  const live = baseInput({
    modality: 'color',
    probe: canonicalControl(getViewTarget('plax'), heart, thorax),
    color: { ...base.color, ...box },
  });
  const core = new SimulatorCore(c, live);
  const cine = (core as unknown as { cine: CineBuffer }).cine;
  let leaking = 0, shown = 0, last = -1;
  for (let i = 0; i < 140; i++) {
    core.step(0.025);
    const f = cine.newest;
    if (i < 8 || !f?.colorVel || f.frameId === last) continue;
    last = f.frameId;
    const sector = { ...computeSectorMapping(f.spec, live.display.width, live.display.height, false, 1), x: 0, y: 0 };
    const neck = visibleAorticNeck(f, sector, live.color);
    if (!(sampleTable(f.tables.arFlowMlps, f.phase) > 1)) {
      // the forward systolic flow colours the same spot of the root
      assert.equal(neck, null, `systolic frame at ${f.phase.toFixed(2)}`);
      continue;
    }
    leaking++;
    if (!neck) continue;
    shown++;
    // a 0.77 cm caliper across the neck, the same one 0.6 cm down the jet, and one along it
    const h = 0.385 * sector.pxPerCm, down = 0.6 * sector.pxPerCm;
    const across = (o: number) =>
      venaContractaPlacement(
        neck,
        { x: neck.x + neck.dx * o - neck.dy * h, y: neck.y + neck.dy * o + neck.dx * h },
        { x: neck.x + neck.dx * o + neck.dy * h, y: neck.y + neck.dy * o - neck.dx * h },
        sector.pxPerCm,
      );
    assert.equal(across(0), 'ok');
    assert.equal(across(down), 'site');
    const along = (s: number) => ({ x: neck.x + s * neck.dx * h, y: neck.y + s * neck.dy * h });
    assert.equal(venaContractaPlacement(neck, along(-1), along(1), sector.pxPerCm), 'angle');
    // without a regurgitant orifice there is no neck to grade
    assert.equal(visibleAorticNeck({ ...f, flow: { ...f.flow, arEroCm2: 0 } }, sector, live.color), null);
  }
  core.dispose();
  // early diastole shows it; later the colour at the neck thins out
  assert.ok(shown >= 3 && shown < leaking, `the neck shows in ${shown} of ${leaking} leaking frames`);
});

test('the AR vena contracta is graded on its own neck, with its own message', () => {
  const spec = getMeasurementSpec('ar-vena-contracta')!;
  const ctx = {
    modality: 'color',
    viewId: 'plax',
    viewScore: 90,
    phase: 0.5,
    phaseMarks: null,
    gate: null,
    segmentStructures: [Structure.AorticRoot, Structure.AorticRoot, Structure.Lvot],
  };
  const placement = (aorticNeckPlacement?: 'ok' | 'site' | 'unseen') =>
    evaluateTechnique(spec, { ...ctx, aorticNeckPlacement }).findings.find((f) => f.code === 'placement')!;
  assert.equal(placement('ok').level, 'ok');
  assert.equal(placement('site').level, 'invalid');
  assert.match(placement('site').message, /válvula aórtica/);
  assert.match(placement(undefined).message, /cuadro diastólico/);
  // the mitral neck does not stand for it
  assert.equal(
    evaluateTechnique(spec, { ...ctx, mitralNeckPlacement: 'ok' }).findings.find((f) => f.code === 'placement')!.level,
    'invalid',
  );
});
