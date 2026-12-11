import test from 'node:test';
import assert from 'node:assert/strict';
import { loadCaseById } from '@/cases';
import { buildCaseModels, REST_PATIENT } from '@/simulator/anatomy/caseModels';
import { computeHeartPose } from '@/simulator/anatomy/heartModel';
import { Tissue } from '@/simulator/anatomy/tissue';
import { cycleStateAt } from '@/simulator/cardiac-cycle/cycleModel';
import { beamFrameFromPose, contactQuality, poseFromControl } from '@/simulator/probe/pose';
import { contactCoupling, TRANSMISSION_FLOOR } from '@/simulator/renderer/acoustic/acoustics';
import { allocPacked, packScene, PARAM_OFFSET } from '@/simulator/renderer/gpu/paramLayout';
import { scenePhysicsFor } from '@/simulator/renderer/scenePhysics';
import { allocPolarFrame, DEFAULT_ACQUISITION, polarSpecFor } from '@/simulator/renderer/types';
import { canonicalControl, getViewTarget } from '@/simulator/windows/viewTargets';
import { beamMarch, ProceduralSliceRenderer } from './sliceRenderer';

const db = (a: number): number => 20 * Math.log10(a);
const couplingAt = (pressure: number): number => contactCoupling(contactQuality(pressure));

test('probe coupling: full at the default pressure, a gentle dB curve on the W/S steps, never zero', () => {
  assert.equal(couplingAt(0.55), 1);
  assert.equal(contactCoupling(1), 1);
  // the W/S keys step pressure by 0.1 (shortcuts.ts)
  assert.ok(Math.abs(db(couplingAt(0.25)) + 2.92) < 0.05, `p 0.25: ${db(couplingAt(0.25)).toFixed(2)} dB`);
  assert.ok(Math.abs(db(couplingAt(0.15)) + 7.36) < 0.05, `p 0.15: ${db(couplingAt(0.15)).toFixed(2)} dB`);
  assert.ok(Math.abs(db(couplingAt(0.05)) + 16.9) < 0.05, `p 0.05: ${db(couplingAt(0.05)).toFixed(2)} dB`);
  let prev = 0;
  for (let p = 0; p <= 1.0001; p += 0.05) {
    const c = couplingAt(p);
    assert.ok(c >= prev, `monotone at p ${p.toFixed(2)}`);
    prev = c;
  }
  assert.equal(contactCoupling(0), TRANSMISSION_FLOOR);
});

test('beam march: partial coupling scales every line by the same factor (no dropped lines)', () => {
  const spec = { ...polarSpecFor(DEFAULT_ACQUISITION, 'low'), lines: 24, samples: 64 };
  const n = spec.lines * spec.samples;
  const tissue = new Uint8Array(n).fill(Tissue.Muscle);
  const loss = new Float32Array(n).fill(0.01);
  const march = (contact: number): Float32Array => {
    const re = new Float32Array(n).fill(1);
    beamMarch(re, new Float32Array(n), new Float32Array(n), tissue, loss, spec, contact,
      new Float32Array((spec.lines + 1) * spec.samples));
    return re;
  };
  const full = march(1);
  const weak = march(contactQuality(0.08));
  for (let i = 0; i < n; i++)
    assert.ok(Math.abs(weak[i]! / full[i]! - contactQuality(0.08)) < 1e-5, `sample ${i}`);
});

test('A4C: low pressure dims every line evenly, as the spectral path does; the default frame is unchanged', () => {
  const c = loadCaseById('normal-excellent');
  const { heart, thorax, tables } = buildCaseModels(c, REST_PATIENT);
  const pose = poseFromControl(thorax, canonicalControl(getViewTarget('a4c'), heart, thorax));
  const spec = polarSpecFor(DEFAULT_ACQUISITION, 'medium');
  const scene = {
    heart,
    thorax,
    heartPose: computeHeartPose(heart, cycleStateAt(tables, 0)),
    physics: scenePhysicsFor(c, DEFAULT_ACQUISITION),
  };
  const renderer = new ProceduralSliceRenderer();
  // the pose is held: only the coupling changes, not the compression the pressure also brings
  const render = (contact: number): Float32Array => {
    const out = allocPolarFrame(spec);
    renderer.render(scene, beamFrameFromPose(pose, contact), spec, 0, out);
    return out.amplitude;
  };
  const { lines, samples } = spec;
  const s0 = Math.floor(0.15 * samples),
    s1 = Math.floor(0.7 * samples);
  const lineSums = (a: Float32Array): number[] =>
    Array.from({ length: lines }, (_, li) => {
      let s = 0;
      for (let si = s0; si < s1; si++) s += a[li * samples + si]!;
      return s;
    });
  const full = render(1);
  assert.deepEqual(render(contactQuality(0.55)), full, 'the default pressure renders the frame at full contact');
  const ref = lineSums(full);
  let previous = Infinity;
  for (const pressure of [0.3, 0.2, 0.15, 0.08, 0.05]) {
    const coupling = contactQuality(pressure);
    const sums = lineSums(render(coupling));
    const ratio = sums.reduce((a, b) => a + b, 0) / ref.reduce((a, b) => a + b, 0);
    assert.ok(Math.abs(ratio / coupling - 1) < 0.05, `p ${pressure}: amplitude ratio ${ratio.toFixed(3)} against ${coupling.toFixed(3)}`);
    assert.ok(ratio < previous, `p ${pressure}: dimmer than the step above`);
    previous = ratio;
    const perLine = sums.map((s, li) => s / ref[li]!);
    const mean = perLine.reduce((a, b) => a + b, 0) / lines;
    const cv = Math.sqrt(perLine.reduce((a, r) => a + (r - mean) ** 2, 0) / lines) / mean;
    assert.ok(cv < 0.05, `p ${pressure}: line-to-line spread ${(cv * 100).toFixed(1)}% (a comb of dropped lines)`);
  }
  // no contact at all: the floor keeps the march finite, and the image sinks into the receiver noise
  assert.ok(render(0).every((v) => Number.isFinite(v) && v < 1e-3), 'no contact draws next to nothing');
  // an M-mode line takes the same coupling
  const S = 400;
  const mmodeSum = (contact: number): number => {
    const amp = new Float32Array(S);
    renderer.renderMmodeLine(scene, beamFrameFromPose(pose, contact), spec, S, 0, 3, amp,
      new Uint8Array(S), new Float32Array(S), new Uint8Array(S));
    return amp.reduce((a, b) => a + b, 0);
  };
  const mmodeRatio = mmodeSum(contactQuality(0.2)) / mmodeSum(1);
  assert.ok(Math.abs(mmodeRatio / contactQuality(0.2) - 1) < 0.05, `M-mode ratio ${mmodeRatio.toFixed(3)}`);
  assert.ok(Number.isFinite(mmodeSum(0)), 'an M-mode line without contact stays finite');
  // the GPU packs the same single coupling on every line (LINE_DROP); CONTACT carries the beam's contact as it is
  const packed = allocPacked();
  const ld = PARAM_OFFSET['LINE_DROP']!;
  for (const contact of [1, contactQuality(0.2), contactQuality(0.05), 0]) {
    packScene(scene, beamFrameFromPose(pose, contact), spec, packed);
    const drops = Array.from(packed.data.subarray(ld, ld + lines));
    assert.deepEqual(drops, new Array<number>(lines).fill(Math.fround(contactCoupling(contact))), `LINE_DROP at ${contact}`);
    assert.equal(packed.data[PARAM_OFFSET['CONTACT']!], Math.fround(contact), `CONTACT at ${contact}`);
  }
});
