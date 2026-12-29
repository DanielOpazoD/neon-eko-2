import assert from 'node:assert/strict';
import type { TestContext } from 'node:test';
import { useHudStore, useSimStore } from '@/app/store';
import { listCases, loadCaseById } from '@/cases';
import { add, dot, normalize, radToDeg, scale, sub } from '@/core/vec3';
import { evaluateTechnique, type GateContext } from '@/education/technique';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { computeHeartPose, heartToTorso } from '@/simulator/anatomy/heartModel';
import { Structure } from '@/simulator/anatomy/tissue';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { computeGroundTruth } from '@/simulator/hemodynamics/groundTruth';
import { getMeasurementSpec } from '@/simulator/measurements/protocol';
import { beamFrameFromPose, poseFromControl } from '@/simulator/probe/pose';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import { recomputeEditedMeasurement } from '@/ui/display/measurementEdit';
import { computeDecelerationTime, stripYForValue } from '@/ui/display/measurementGeometry';
import { computeLivePreview } from '@/ui/display/measurementPreview';
import { handleMeasurementToolClick } from '@/ui/display/measurementTools';
import { baseInput } from './baseInput';
import type { SimOutput } from './protocol';
import { SimulatorCore } from './simulatorCore';

function checkLateralMapse() {
  for (const id of [
    'normal-excellent-window',
    'pulmonary-hypertension-rv',
    'hocm-sam',
    'hfpef-concentric-lvh',
    'hfref-severe-mr',
    'pericardial-effusion-tamponade',
  ]) {
    const c = loadCaseById(id);
    const { heart, tables } = buildCaseModels(c, REST_PATIENT);
    const lateral = (phase: number) => {
      const basal = computeHeartPose(heart, cycleStateAt(tables, phase)).basal!;
      return basal.lv + basal.delta;
    };
    const excursion = lateral(tables.timings.ejectionEndS / tables.rrS) - lateral(0);
    const truth = computeGroundTruth(c, tables, { heart });
    assert.equal(truth.lv.mapseCm, c.physiology.mapseCm, id);
    assert.ok(Math.abs(truth.lv.mapseLateralCm / excursion - 1) <= 0.05, id);
    assert.equal(getMeasurementSpec('mapse')!.truth(truth), truth.lv.mapseLateralCm, id);
  }
}

function gradeTapse(hud: SimOutput) {
  return evaluateTechnique(getMeasurementSpec('tapse')!, {
    modality: 'm-mode',
    viewId: hud.view?.bestViewId ?? null,
    viewScore: hud.view?.score ?? null,
    phase: hud.phase,
    phaseMarks: hud.acquisition?.phaseMarks ?? null,
    gate: hud.gate,
  });
}

export function runTapseChecks(t: TestContext) {
  const viewId = 'rv-focused';
  for (const { id } of listCases()) {
    const core = new SimulatorCore(loadCaseById(id), baseInput());
    try {
      const aim = core.request({ kind: 'canonicalControl', viewId });
      assert.ok(aim?.kind === 'canonicalControl' && aim.cursorThetaRad != null && aim.gateDepthCm != null, id);
      const { heart, thorax, tables } = core.models;
      const probe = aim.control;
      const beam = beamFrameFromPose(poseFromControl(thorax, probe));
      // Independently locate the lateral edge of the rendered ring at both endpoints.
      const hinge = (phase: number) => {
        const { swingX, valves: { tv } } = computeHeartPose(heart, cycleStateAt(tables, phase));
        return heartToTorso(heart.frame, { x: swingX + tv.cx - tv.R, y: tv.cy, z: tv.cz });
      };
      const motion = normalize(sub(hinge(tables.timings.pulmonaryCloseS / tables.rrS), hinge(0)));
      const check = (cursorThetaRad: number, gateDepthCm: number) => {
        core.setInput(baseInput({ probe, modality: 'm-mode', cursorThetaRad, gateDepthCm }));
        const hud = core.step(0.032)!;
        const angle = hud.gate?.annularMotionAngleDeg;
        const ray = add(scale(beam.forward, Math.cos(cursorThetaRad)), scale(beam.lateral, Math.sin(cursorThetaRad)));
        const expected = radToDeg(Math.acos(Math.abs(dot(ray, motion))));
        assert.ok(angle != null && angle <= 25 && Math.abs(angle - expected) < 0.01, id + ' ' + angle + '°');
        const grade = gradeTapse(hud);
        assert.equal(grade.score, 1, id + JSON.stringify(grade.findings));
        assert.ok(!grade.findings.some(f => f.code === 'alignment' && f.level === 'warn'), id);
        return angle;
      };
      const preset = check(aim.cursorThetaRad, aim.gateDepthCm);
      const auto = core.request({ kind: 'autoDopplerTarget', target: 'tapse' });
      assert.ok(auto?.kind === 'autoDopplerTarget' && auto.result.ok && auto.result.modality === 'm-mode', id);
      const guided = check(auto.result.thetaRad, auto.result.rCm);
      t.diagnostic(`${id} TAPSE preset ${preset.toFixed(2)}° · auto ${guided.toFixed(2)}°`);
    } finally {
      core.dispose();
    }
  }
}

function checkMMode() {
  const warnings = (id: string, viewId: string, gate: GateContext, modality = 'm-mode') =>
    evaluateTechnique(getMeasurementSpec(id)!, {
      modality,
      viewId,
      gate,
      viewScore: 90,
      phase: 0,
      phaseMarks: null,
    })
      .findings.filter((f) => f.level === 'warn')
      .map((f) => f.message)
      .join(' ');
  const c = loadCaseById('normal-excellent-window');
  const { heart, thorax } = buildCaseModels(c, REST_PATIENT);
  const probe = canonicalControl(getViewTarget('a4c'), heart, thorax);
  const core = new SimulatorCore(
    c,
    baseInput({ modality: 'm-mode', probe, cursorThetaRad: -0.58, gateDepthCm: 12.6 }),
  );
  try {
    const aligned = core.step(0.032)!.gate!;
    assert.equal(getMeasurementSpec('tapse')!.maxAngleDeg, 25);
    assert.ok(aligned.annularMotionAngleDeg! <= 25);
    assert.equal(warnings('tapse', 'a4c', aligned), '');
    // Slide 2 cm and steer back across the RV wall, oblique to the hinge excursion.
    core.setInput(baseInput({
      modality: 'm-mode', probe: { ...probe, u: probe.u + 2 }, cursorThetaRad: -0.68, gateDepthCm: 12.6,
    }));
    const oblique = core.step(0.032)!;
    const gate = oblique.gate!;
    assert.equal(oblique.view?.bestViewId, 'a4c');
    assert.ok(gate.annularMotionAngleDeg! > 25 && !gate.flowPresent);
    const grade = gradeTapse(oblique);
    assert.equal(grade.score, 0.75, JSON.stringify(grade.findings));
    assert.deepEqual(grade.findings.filter(f => f.level !== 'ok').map(f => f.code), ['alignment']);
    assert.match(warnings('tapse', 'a4c', gate), /TAPSE.*vista enfocada en el VD/);
    assert.equal(warnings('tapse', 'a4c', { ...gate, annularMotionAngleDeg: 25 }), '');
    for (const id of ['ivc-diameter', 'ivc-diameter-inspiration']) {
      const ivc = { ...gate, lineStructures: [Structure.Ivc] };
      assert.match(warnings(id, 'subcostal-ivc', ivc), /traslación.*diafragma.*2D.*perpendicular/);
      assert.equal(warnings(id, 'subcostal-ivc', ivc, '2d'), '');
    }
    for (const id of ['lv-edd', 'lv-esd', 'ivsd', 'lvpwd']) {
      const lv = {
        ...gate,
        lineStructures: getMeasurementSpec(id)!.placement!.structures,
        lvAxisObliquityDeg: 16,
      };
      assert.match(warnings(id, 'plax', lv), /oblicuo.*2D.*AMM/);
      assert.equal(warnings(id, 'plax', { ...lv, lvAxisObliquityDeg: 15 }), '');
      assert.equal(warnings(id, 'psax-mv', lv), '');
    }
  } finally {
    core.dispose();
  }
}

function checkPht() {
  const original = useSimStore.getState();
  const originalHud = useHudStore.getState().hud;
  const c = loadCaseById('aortic-regurgitation-severe');
  const { heart, thorax } = buildCaseModels(c, REST_PATIENT);
  const probe = canonicalControl(getViewTarget('a5c'), heart, thorax);
  const core = new SimulatorCore(
    c,
    baseInput({ modality: 'cw', probe, display: { width: 480, height: 600 } }),
  );
  try {
    const frame = core.step(0.05)!;
    // An analytic 185 ms pressure decay sampled twice on one frozen sweep.
    const strip = {
      ...frame.strip,
      x: 0,
      width: 480,
      columns: 480,
      headColumn: 300,
      headTimeS: 1.5,
      positionSinceS: undefined,
      secondsPerColumn: 0.005,
      topValue: 5,
      bottomValue: -5,
    };
    const hud = { ...frame, frozen: true, strip };
    const point = (tMs: number) => ({
      x: 100 + tMs / 5,
      y: stripYForValue(4.5 * 2 ** (-tMs / 370), strip),
    });
    const a = point(0),
      b = point(300);
    const mitral = computeDecelerationTime(a, b, strip, 'mitral-pht')!;
    assert.equal(mitral.valueMs, 0.29 * mitral.dtMs);
    assert.ok(mitral.valueMs > 200);
    assert.equal(computeDecelerationTime(a, { ...b, y: stripYForValue(0, strip) }, strip, 'ar-pht'), null);
    assert.equal(computeLivePreview('slope', 'ar-pht', [a], b, hud, 'cw')?.label, 'PHT 185 ms');
    useSimStore.setState({ caseId: c.id, mode: 'sandbox', modality: 'cw', frozen: true, measurements: [] });
    original.setActiveMeasurement('ar-pht');
    const pending = { points: [] };
    for (const p of [a, b]) handleMeasurementToolClick(p, 1, hud, pending, () => {});
    const manual = useSimStore.getState().measurements.at(-1)!;
    assert.equal(manual.measurementId, 'ar-pht');
    assert.ok(Math.abs(manual.value - 185) < 0.1);
    const edited = recomputeEditedMeasurement(manual, 1, point(345), hud, {
      phaseMarks: null,
      lvLengthCm: null,
      color: original.color,
    });
    assert.ok(edited && Math.abs(edited.patch.value! - 185) < 0.1);
  } finally {
    core.dispose();
    useSimStore.setState(original, true);
    useHudStore.getState().setHud(originalHud);
  }
}

export function runMeasurementChecks() {
  checkLateralMapse();
  checkMMode();
  checkPht();
}
