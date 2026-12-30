import assert from 'node:assert/strict';
import test from 'node:test';
import { loadCaseById } from '@/cases';
import type { CaseDefinition } from '@/cases/schema';
import { add, dot, normalize, scale, sub } from '@/core/vec3';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { heartDirToTorso, heartToTorso } from '@/simulator/anatomy/heartFrame';
import { computeHeartPose, heartAnchors } from '@/simulator/anatomy/heartModel';
import { sceneClassifier } from '@/simulator/anatomy/sceneClassifier';
import { makeSample, Structure, Tissue } from '@/simulator/anatomy/tissue';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { baseInput } from '@/simulator/core/baseInput';
import { SimulatorCore } from '@/simulator/core/simulatorCore';
import { stepProbe } from '@/simulator/probe/pose';
import { canonicalBeam, canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import {
  AORTIC_ABDOMINAL_EDGE,
  AORTIC_DESCENDING_EDGE,
  aorticSectionFlow,
  buildAorticNetwork,
  descendingAortaReversalMps,
  sampleAorticNetwork,
} from './flow-primitives/aorticNetwork';
import { buildFlowParams, sampleFlow, type FlowSample } from './flow-primitives/flowField';
import { SPECTRAL_BINS } from './spectral/spectrum';

for (const id of ['normal-excellent', 'aortic-regurgitation-severe']) {
  const ar = id === 'aortic-regurgitation-severe';
  test(`${id}: aortic storage, hiatus continuity and terminal flows balance throughout the beat`, () => {
    const { heart, thorax, tables } = buildCaseModels(loadCaseById(id), REST_PATIENT);
    for (let i = 0; i < 40; i++) {
      const phase = i / 40;
      const hp = computeHeartPose(heart, cycleStateAt(tables, phase));
      const n = buildAorticNetwork(heart, thorax, tables, hp, phase);
      const residual = n.inflowMlps - n.storageMlps.reduce((a, b) => a + b, 0)
        - n.outletsMlps.reduce((a, b) => a + b, 0);
      assert.ok(Math.abs(residual) < 1e-6, `phase ${phase}: residual ${residual} mL/s`);
      assert.deepEqual(n.edges[AORTIC_DESCENDING_EDGE]![1], n.edges[AORTIC_ABDOMINAL_EDGE]![0]);
      const proximal = aorticSectionFlow(n, AORTIC_ABDOMINAL_EDGE, 0);
      const distal = aorticSectionFlow(n, AORTIC_ABDOMINAL_EDGE, 1);
      assert.equal(proximal, aorticSectionFlow(n, AORTIC_DESCENDING_EDGE, 1));
      assert.ok(Math.abs(distal - n.outletsMlps[3]!) < 1e-6);
      assert.ok(Math.abs(proximal - n.storageMlps[AORTIC_ABDOMINAL_EDGE]! - distal - n.outletsMlps[4]!) < 1e-6);
      if (phase === 0) {
        const thoracicEdv = descendingAortaReversalMps(n);
        // Pin the pre-extension suprasternal calibration independently of the new PW gate.
        assert.ok(ar ? Math.abs(thoracicEdv - 0.30994785) < 1e-7 : thoracicEdv === 0);
      }
      if (phase === 0.3) assert.ok(proximal > distal && distal > 0 && n.outletsMlps[4]! > 0);
      if (phase === 0 || phase === 0.3) {
        const sampleNearHiatus = (edge: number, u: number) => {
          const [a, b] = n.edges[edge]!;
          const p = add(a.p, scale(sub(b.p, a.p), u));
          const f: FlowSample = { vx: 0, vy: 0, vz: 0, dispersion: 0, present: 0 };
          assert.ok(sampleAorticNetwork(heart, thorax, tables, hp, phase, p.x, p.y, p.z, f));
          return f;
        };
        const above = sampleNearHiatus(AORTIC_DESCENDING_EDGE, 1 - 1e-6);
        const below = sampleNearHiatus(AORTIC_ABDOMINAL_EDGE, 1e-6);
        assert.ok(Math.hypot(above.vx - below.vx, above.vy - below.vy, above.vz - below.vz) < 1e-5);
      }
      // Exclude the short valve closure transient. Include the end of diastole on both sides of phase zero.
      const timeS = phase * tables.rrS;
      if (timeS > tables.timings.ejectionEndS + 0.01 || timeS < tables.timings.ejectionStartS - 0.01) {
        for (const u of [0.05, 0.25, 0.5, 1]) {
          const flow = aorticSectionFlow(n, AORTIC_ABDOMINAL_EDGE, u);
          assert.ok(ar ? flow < 0 : flow > 0, `phase ${phase}, u ${u}: ${flow} mL/s`);
        }
      }
    }
  });

  test(`${id}: PW samples the abdominal lumen from both subcostal windows, preserving projected polarity`, () => {
    const c = loadCaseById(id);
    const { heart, thorax } = buildCaseModels(c, REST_PATIENT);
    // Start at the real presets and fan toward the proximal abdominal lumen.
    // The third approach aims caudally at a distal section. This improves the
    // angle and reverses BOTH signs. Lower the frequency to avoid PW aliasing.
    for (const [view, v, tiltDeg, rockDeg, gateDepthCm] of [
      ['subcostal-ivc', -12, -23, -23, ar ? 14 : 13.9],
      ['subcostal-4c', -12, ar ? -29 : -31, ar ? 5 : 0, ar ? 13.7 : 13.6],
      ['subcostal-ivc', -8, -39, -63, ar ? 17.4 : 17.3],
    ] as const) {
      const initial = canonicalControl(getViewTarget(view), heart, thorax);
      const probe = stepProbe({ ...initial, v }, { tiltDeg, rockDeg });
      const input = baseInput({ modality: 'pw', probe, gateDepthCm });
      const distal = v === -8;
      const antegrade = distal ? -1 : 1;
      input.settings = {
        ...input.settings, depthCm: distal ? 21 : 18, focusCm: distal ? 17 : 14,
        frequencyMHz: distal ? 1.5 : 2, harmonics: false,
      };
      input.spectral = { ...input.spectral, wallFilterMps: 0.01, scaleMps: distal ? 1.1 : 0.85 };
      const core = new SimulatorCore(c, input);
      try {
        let out = null;
        for (let i = 0; i < 20; i++) out = core.step(0.05) ?? out;
        assert.equal(out?.view?.bestViewId, view);
        assert.ok(out?.gate?.flowPresent);
        assert.equal(out.gate.structure, Structure.DescendingAorta);
        assert.equal(out.gate.tissue, Tissue.Blood);
        assert.equal(out.gate.abdominalAntegradeSign, antegrade);
        assert.ok(out.gate.flowAngleDeg !== null && out.gate.flowAngleDeg < (distal ? 60 : 81));
        assert.ok(out.structure.includes(Structure.DescendingAorta));
        const strip = core.spectralStrip;
        const { topValue, bottomValue } = out.strip;
        const medianPeak = (start: number, end: number) => {
          const values: number[] = [];
          for (let i = 0; i < strip.head; i++) {
            if (strip.phase[i]! < start || strip.phase[i]! >= end) continue;
            const col = strip.data!.subarray(i * SPECTRAL_BINS, (i + 1) * SPECTRAL_BINS);
            const peak = col.indexOf(Math.max(...col));
            values.push(topValue - (peak + 0.5) * (topValue - bottomValue) / SPECTRAL_BINS);
          }
          assert.ok(values.length >= 5);
          return values.sort((a, b) => a - b)[values.length >> 1]!;
        };
        assert.ok(antegrade * medianPeak(0.18, 0.3) > 0.1);
        for (const peak of [medianPeak(0.54, 0.7), medianPeak(0.7, 0.85), medianPeak(0.9, 1), medianPeak(0, 0.05)]) {
          const axial = antegrade * peak;
          assert.ok(ar ? axial < (distal ? -0.18 : -0.08) : axial > 0.01, `${view} diastolic velocity ${peak} m/s`);
        }
      } finally {
        core.dispose();
      }
    }
  });
}

function hepaticWaves(c: CaseDefinition, patient = REST_PATIENT) {
  const { heart, thorax, tables } = buildCaseModels(c, patient);
  const params = buildFlowParams(c, heart, tables, thorax);
  const probe = canonicalBeam(getViewTarget('subcostal-ivc'), heart, thorax);
  const { hvA, hvB } = heartAnchors(heart);
  // Avoid the enlarged IVC at the confluence in the high-RAP fixtures.
  const point = add(scale(hvA, 0.15), scale(hvB, 0.85));
  const peak = (t: number) => {
    const phase = t / tables.rrS;
    const hp = computeHeartPose(heart, cycleStateAt(tables, phase));
    const p = { ...point, x: point.x + hp.swingX };
    const pos = heartToTorso(heart.frame, p);
    const sample = makeSample();
    sceneClassifier({ heart, thorax, heartPose: hp })(pos.x, pos.y, pos.z, sample);
    assert.equal(sample.tissue, Tissue.Blood);
    assert.equal(sample.structure, Structure.HepaticVein);
    const f: FlowSample = { vx: 0, vy: 0, vz: 0, dispersion: 0, present: 0 };
    sampleFlow(params, tables, hp, phase, p.x, p.y, p.z, f, sample.structure);
    assert.equal(f.present, 1);
    const velocity = heartDirToTorso(heart.frame, { x: f.vx, y: f.vy, z: f.vz });
    return -dot(normalize(sub(pos, probe.origin)), velocity);
  };
  const tm = tables.timings;
  return {
    s: peak((tm.pulmonaryOpenS + tm.pulmonaryCloseS) / 2),
    d: peak(tm.tricuspidOpenS + tm.eAccelS),
    ar: tm.hasAWave ? peak((tm.aStartS + tm.aEndS) / 2) : null,
  };
}

test('hepatic Doppler distinguishes moderate TR blunting from severe systolic reversal in a cloned fixture', () => {
  const normal = hepaticWaves(loadCaseById('normal-excellent'));
  assert.ok(normal.s < normal.d && normal.d < 0 && normal.ar! > 0);
  const moderateCase = loadCaseById('pulmonary-hypertension-rv');
  const moderate = hepaticWaves(moderateCase);
  assert.ok(moderate.d < moderate.s && moderate.s < 0);
  const severeCase = structuredClone(moderateCase);
  severeCase.hemodynamics.regurgitation.tr!.eroaCm2 = 0.42;
  const severe = hepaticWaves(severeCase);
  assert.ok(severe.s > 0.2 && severe.d < 0);
  assert.equal(moderateCase.hemodynamics.regurgitation.tr?.eroaCm2, 0.3);
});

test('tamponade reverses hepatic D on expiration and restores forward flow on inspiration', () => {
  const c = loadCaseById('pericardial-effusion-tamponade');
  const exp = hepaticWaves(c);
  const insp = hepaticWaves(c, { ...REST_PATIENT, respiration: 'inspiration' });
  assert.ok(exp.s < 0 && exp.d > 0.1 && insp.s < 0 && insp.d < -0.1);
});
